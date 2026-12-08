// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Session extension for multi-file scanning, providing a shared footer cache.

use std::any::Any;
use std::fmt;
use std::fmt::Debug;
use std::sync::Arc;

use vortex_buffer::ByteBuffer;
use vortex_session::SessionExt;
use vortex_session::SessionGuard;
use vortex_session::SessionVar;
use vortex_utils::aliases::hash_map::HashMap;

use crate::footer::Footer;

/// The largest user-defined metadata, in bytes, that the cache keeps for one file.
///
/// Larger metadata would take the room of many footers, so it is read again on each open.
const MAX_CACHED_METADATA_BYTES: usize = 1024 * 1024;

/// Session state for multi-file scanning.
///
/// Provides a shared, in-memory footer cache so that repeated scans over the same files
/// avoid redundant footer I/O. A file opened with its user-defined metadata also keeps that
/// metadata in the cache, up to 1 MiB per file, so later opens that include metadata do not
/// read it again. The cache is bounded by the approximate memory its entries hold (see
/// [`Footer::approx_byte_size`]) and lives as long as the
/// [`VortexSession`](vortex_session::VortexSession).
///
/// # Future Work
///
/// Consider generalizing this cache into [`VortexOpenOptions`](crate::VortexOpenOptions) so
/// that single-file opens also benefit from session-level footer caching.
#[derive(Clone)]
pub struct MultiFileSession {
    footer_cache: moka::sync::Cache<String, CachedFile>,
}

/// The cached parts of an opened file.
#[derive(Clone)]
pub(crate) struct CachedFile {
    pub(crate) footer: Footer,
    /// The user-defined metadata segments, when an open has loaded them.
    pub(crate) metadata: Option<Arc<HashMap<String, ByteBuffer>>>,
}

impl CachedFile {
    /// The approximate size of the entry in KiB, as the cache weigher expects, rounded up so
    /// that no entry is free to cache.
    fn weight(&self) -> u32 {
        let footer_bytes = self.footer.approx_byte_size().unwrap_or(10 * 1024);
        let metadata_bytes = self.metadata.as_deref().map_or(0, metadata_size);

        u32::try_from((footer_bytes + metadata_bytes).div_ceil(1024).max(1)).unwrap_or(u32::MAX)
    }
}

fn metadata_size(metadata: &HashMap<String, ByteBuffer>) -> usize {
    metadata
        .iter()
        .map(|(key, value)| key.len() + value.len())
        .sum()
}

impl MultiFileSession {
    /// The footer cache limit of [`MultiFileSession::default`].
    pub const DEFAULT_FOOTER_CACHE_BYTES: u64 = 100 << 20;

    /// Creates a session whose footer cache holds footers totalling about `max_bytes`.
    pub fn new(max_bytes: u64) -> Self {
        Self {
            footer_cache: moka::sync::Cache::builder()
                // Capacity and weigher are in KiB
                .max_capacity(max_bytes / 1024)
                .weigher(|_k, file: &CachedFile| file.weight())
                .build(),
        }
    }
}

impl Default for MultiFileSession {
    fn default() -> Self {
        Self::new(Self::DEFAULT_FOOTER_CACHE_BYTES)
    }
}

impl Debug for MultiFileSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiFileSession")
            .field("footer_cache_entry_count", &self.footer_cache.entry_count())
            .finish()
    }
}

impl MultiFileSession {
    /// Retrieve a cached footer for the given file path.
    pub fn get_footer(&self, path: &str) -> Option<Footer> {
        self.footer_cache.get(path).map(|file| file.footer)
    }

    /// Retrieve the cached footer and metadata for the given file path.
    pub(crate) fn get_file(&self, path: &str) -> Option<CachedFile> {
        self.footer_cache.get(path)
    }

    /// Store a footer, and the metadata when it was loaded, under the given file path.
    ///
    /// An entry without metadata keeps the metadata that a concurrent open has already cached.
    pub(crate) fn put_file(&self, path: &str, mut file: CachedFile) {
        if file
            .metadata
            .as_deref()
            .is_some_and(|metadata| metadata_size(metadata) > MAX_CACHED_METADATA_BYTES)
        {
            file.metadata = None;
        }

        self.footer_cache
            .entry(path.to_string())
            .and_upsert_with(|existing| match existing {
                Some(existing) if file.metadata.is_none() => CachedFile {
                    footer: file.footer,
                    metadata: existing.into_value().metadata,
                },
                _ => file,
            });
    }
}

impl SessionVar for MultiFileSession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Extension trait for accessing the [`MultiFileSession`] from a session.
pub(super) trait MultiFileSessionExt: SessionExt {
    /// Returns a reference to the [`MultiFileSession`] state.
    fn multi_file(&self) -> SessionGuard<'_, MultiFileSession> {
        self.get::<MultiFileSession>()
    }
}

impl<S: SessionExt> MultiFileSessionExt for S {}

#[cfg(test)]
mod tests {
    use std::sync::LazyLock;

    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::arrays::VarBinArray;
    use vortex_buffer::ByteBuffer;
    use vortex_buffer::ByteBufferMut;
    use vortex_buffer::buffer;
    use vortex_error::VortexResult;
    use vortex_io::session::RuntimeSession;
    use vortex_layout::session::LayoutSession;
    use vortex_session::VortexSession;

    use super::*;
    use crate::OpenOptionsSessionExt;
    use crate::WriteOptionsSessionExt;

    static SESSION: LazyLock<VortexSession> = LazyLock::new(|| {
        let session = VortexSession::empty()
            .with::<LayoutSession>()
            .with::<RuntimeSession>();
        crate::register_default_encodings(&session);
        crate::enable_all_registered_array_encodings(&session);
        session
    });

    /// A struct of `groups` structs of ten columns each.
    fn nested_array(groups: usize) -> VortexResult<ArrayRef> {
        let columns = (0..groups)
            .map(|g| {
                let leaves = (0..10)
                    .map(|l| {
                        let leaf = if l % 2 == 0 {
                            buffer![1i64, 2, 3].into_array()
                        } else {
                            VarBinArray::from(vec!["a", "b", "c"]).into_array()
                        };
                        (format!("leaf_column_{l:02}"), leaf)
                    })
                    .collect::<Vec<_>>();
                Ok((
                    format!("group_{g:03}"),
                    StructArray::from_fields(&leaves)?.into_array(),
                ))
            })
            .collect::<VortexResult<Vec<_>>>()?;
        Ok(StructArray::from_fields(&columns)?.into_array())
    }

    fn cached(footer: Footer) -> CachedFile {
        CachedFile {
            footer,
            metadata: None,
        }
    }

    async fn footer(groups: usize) -> VortexResult<Footer> {
        let mut buf = ByteBufferMut::empty();
        SESSION
            .write_options()
            .write(&mut buf, nested_array(groups)?.to_array_stream())
            .await?;
        Ok(SESSION
            .open_options()
            .open_buffer(ByteBuffer::from(buf))?
            .footer()
            .clone())
    }

    #[tokio::test]
    async fn footer_size_scales_with_fields() -> VortexResult<()> {
        let narrow = footer(10).await?;
        let wide = footer(100).await?;
        let narrow_size = narrow.approx_byte_size().unwrap_or_default();
        let wide_size = wide.approx_byte_size().unwrap_or_default();
        assert!(
            wide_size > 8 * narrow_size,
            "a footer with 10x the fields weighs {wide_size} bytes against {narrow_size}"
        );
        // The serialized footer takes about 200 bytes per leaf; the parsed one holds far more.
        assert!(wide_size > 1000 * 1000, "{wide_size}");
        Ok(())
    }

    #[tokio::test]
    async fn footer_cache_evicts_wide_footers_at_its_byte_limit() -> VortexResult<()> {
        let wide = footer(100).await?;
        let session = MultiFileSession::new(16 << 20);
        for i in 0..50 {
            session.put_file(&format!("file-{i}.vortex"), cached(wide.clone()));
        }
        session.footer_cache.run_pending_tasks();

        // Each footer holds over 1 MB, so 16 MiB fits at most 16 of them.
        let entries = session.footer_cache.entry_count();
        assert!((1..=16).contains(&entries), "{entries} footers cached");
        assert!(session.footer_cache.weighted_size() <= 16 << 10);
        Ok(())
    }

    #[tokio::test]
    async fn footer_under_a_kib_still_weighs() -> VortexResult<()> {
        let footer = footer(1).await?;
        for (bytes, kib) in [(0, 1), (1024, 1), (1025, 2)] {
            assert_eq!(
                cached(footer.clone().with_approx_byte_size(bytes)).weight(),
                kib
            );
        }

        let tiny = footer.clone().with_approx_byte_size(100);
        let session = MultiFileSession::new(16 << 10);
        session.put_file("tiny.vortex", cached(tiny));
        session.footer_cache.run_pending_tasks();
        assert_eq!(session.footer_cache.weighted_size(), 1);

        let sub_kib = MultiFileSession::new(512);
        sub_kib.put_file("tiny.vortex", cached(footer.with_approx_byte_size(100)));
        sub_kib.footer_cache.run_pending_tasks();
        assert_eq!(sub_kib.footer_cache.entry_count(), 0);
        Ok(())
    }
}
