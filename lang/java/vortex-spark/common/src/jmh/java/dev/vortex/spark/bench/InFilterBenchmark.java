// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.spark.bench;

import dev.vortex.spark.VortexOptions;
import dev.vortex.spark.io.VortexIo;
import dev.vortex.spark.read.VortexPartitionReader;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.stream.LongStream;
import java.util.stream.Stream;
import org.apache.hadoop.conf.Configuration;
import org.apache.spark.paths.SparkPath;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.catalyst.InternalRow;
import org.apache.spark.sql.execution.datasources.PartitionedFile;
import org.apache.spark.sql.sources.EqualTo;
import org.apache.spark.sql.sources.Filter;
import org.apache.spark.sql.sources.In;
import org.apache.spark.sql.sources.Or;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructType;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;
import org.openjdk.jmh.infra.Blackhole;

/** Compares {@code column IN (...)} pushed as a set with the same filter pushed as an OR of equalities. */
@State(Scope.Benchmark)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(2)
public class InFilterBenchmark {
    private static final long ROWS = 2_000_000;
    /** Coprime with ROWS, so that multiplying ids by it shuffles them. */
    private static final long SHUFFLE = 1_234_567;

    private static final StructType SCHEMA = new StructType()
            .add("sorted", DataTypes.LongType)
            .add("number", DataTypes.LongType)
            .add("key", DataTypes.StringType)
            .add("category", DataTypes.StringType);

    /** Zones prune only {@code sorted}, whose values are spread evenly over the file. */
    @Param({"sorted", "number", "key", "category"})
    private String column;

    @Param({"2", "8", "16"})
    private int values;

    @Param({"set", "or"})
    private String form;

    private Path directory;
    private VortexOptions options;
    private VortexIo io;
    private PartitionedFile file;
    private Filter filter;

    @Setup(Level.Trial)
    public void setUp() throws IOException {
        directory = Files.createTempDirectory("in-filter");
        String shuffled = "(id * " + SHUFFLE + ") % " + ROWS;
        try (SparkSession spark = BenchmarkSparkSession.create("InFilterBenchmark")) {
            spark.range(0, ROWS, 1, 1)
                    .selectExpr(
                            "id AS sorted",
                            shuffled + " AS number",
                            "concat('key-', sha2(CAST(" + shuffled + " AS STRING), 256)) AS key",
                            "concat('category-', " + shuffled + " % 1000) AS category")
                    .write()
                    .format("vortex")
                    .save(directory.resolve("data").toString());
            filter = filter(spark);
        }
        Path data;
        try (Stream<Path> files = Files.list(directory.resolve("data"))) {
            data = files.filter(path -> path.toString().endsWith(".vortex"))
                    .findFirst()
                    .orElseThrow();
        }
        options = VortexOptions.of(Map.of());
        io = VortexIo.create(options, new Configuration());
        long length = Files.size(data);
        file = new PartitionedFile(
                InternalRow.empty(),
                SparkPath.fromPathString(data.toUri().toString()),
                0,
                length,
                new String[0],
                0,
                length,
                scala.collection.immutable.Map$.MODULE$.empty());
    }

    private Filter filter(SparkSession spark) {
        long[] ids =
                LongStream.range(0, values).map(i -> i * (ROWS / values) + 7).toArray();
        Object[] literals =
                switch (column) {
                    case "sorted", "number" -> Arrays.stream(ids).boxed().toArray();
                    case "key" ->
                        Arrays.stream(ids)
                                .mapToObj(id -> spark.sql("SELECT concat('key-', sha2('" + id + "', 256))")
                                        .first()
                                        .getString(0))
                                .toArray();
                    case "category" ->
                        LongStream.range(0, values)
                                .mapToObj(i -> "category-" + (i * 61 + 7))
                                .toArray();
                    default -> throw new IllegalArgumentException(column);
                };
        return form.equals("set") ? new In(column, literals) : or(literals, 0, literals.length);
    }

    private Filter or(Object[] literals, int from, int to) {
        if (to - from == 1) {
            return new EqualTo(column, literals[from]);
        }
        int middle = (from + to) >>> 1;
        return new Or(or(literals, from, middle), or(literals, middle, to));
    }

    /** Reads the matching rows' {@code sorted} column. */
    @Benchmark
    public long filteredScan(Blackhole blackhole) throws IOException {
        long rows = 0;
        StructType read = new StructType().add("sorted", DataTypes.LongType);
        try (VortexPartitionReader reader = new VortexPartitionReader(
                file, SCHEMA, read, new StructType(), io, options, new Filter[] {filter}, true)) {
            while (reader.next()) {
                var batch = reader.get();
                rows += batch.numRows();
                blackhole.consume(batch);
            }
        }
        long expected = column.equals("category") ? values * (ROWS / 1000) : values;
        if (rows != expected) {
            throw new IllegalStateException("read " + rows + " rows, not " + expected);
        }
        return rows;
    }

    @TearDown(Level.Trial)
    public void tearDown() throws IOException {
        org.apache.hadoop.fs.FileUtil.fullyDelete(directory.toFile());
    }
}
