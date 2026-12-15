using System.IO;
using System.Text.Json;

namespace ForecastDesk;

internal record Stage(string Id, string Label, bool Manual, Dependency[] Dependencies, string? Protocol)
{
    public override string ToString() => Label;
}
internal record Dependency(string Id, string Label);
internal record RunRequest(string Stage, string DataDir, string Device, Dictionary<string, JsonElement>? Selection,
    Dictionary<string, string> Inputs, string? Name = null, Dictionary<string, JsonElement>? ModelParameters = null);
internal record RunSummary(Dictionary<string, double?> Metrics, int Observations, string Horizon, string Split,
    string Scale, string SupportHash);

internal class RunRecord
{
    public string Id { get; init; } = "";
    public string Label { get; init; } = "";
    public string? Name { get; init; }
    public string Stage { get; init; } = "";
    public string Status { get; set; } = "";
    public string StartedAt { get; init; } = "";
    public string? DatasetHash { get; init; }
    public string? PreparedData { get; init; }
    public string? Error { get; init; }
    public Dictionary<string, JsonElement>? Selection { get; init; }
    public RunSummary? Summary { get; init; }
    public string[] Artifacts { get; init; } = [];
    public string Directory { get; set; } = "";
    public override string ToString() => Title;
    public string DisplayName => string.IsNullOrWhiteSpace(Name) ? Label : Name;
    public string Title => StartedAt.Length >= 19
        ? $"{DisplayName} · {StartedAt[..19].Replace('T', ' ')}"
        : DisplayName;
}

internal record Artifact(string Name, string Path);

internal class RunStore(string repository, string history)
{
    private string DatasetRoot => Path.Combine(repository, "outputs", "chinese_boiler_dataset");

    internal string CreateRequest(RunRequest request)
    {
        var folder = Path.Combine(history, $"{DateTime.UtcNow:yyyyMMdd-HHmmss}-{Guid.NewGuid():N}"[..26]);
        Directory.CreateDirectory(folder);
        var path = Path.Combine(folder, "request.json");
        File.WriteAllText(path, JsonSerializer.Serialize(request, PipelineClient.Json));
        return path;
    }

    internal static void RecordExit(string directory, int code, bool cancelled)
    {
        File.WriteAllText(Path.Combine(directory, "desktop-exit.json"),
            JsonSerializer.Serialize(new { code, cancelled }, PipelineClient.Json));
    }

    internal List<RunRecord> Read()
    {
        var runs = Directory.Exists(history)
            ? Directory.EnumerateDirectories(history).Select(ReadRun).OfType<RunRecord>()
                .OrderByDescending(record => record.Id, StringComparer.Ordinal).ToList()
            : [];

        var final = Path.Combine(DatasetRoot, "final");
        var finalManifest = ReadJson<JsonElement>(Path.Combine(final, "manifest.json"));
        if (finalManifest.ValueKind == JsonValueKind.Object &&
            finalManifest.TryGetProperty("status", out var status) && status.GetString() == "completed" &&
            finalManifest.TryGetProperty("artifact_sha256", out var hashes))
        {
            runs.Add(new RunRecord
            {
                Id = "portfolio-final", Label = "Final portfolio run", Status = "completed", Directory = final,
                Artifacts = hashes.EnumerateObject().Select(item => item.Name).Prepend("README.md").ToArray()
            });
        }
        return runs;
    }

    internal static RunRecord? ReadRun(string directory)
    {
        var record = ReadJson<RunRecord>(Path.Combine(directory, "manifest.json"));
        if (record is null)
        {
            var request = ReadJson<RunRequest>(Path.Combine(directory, "request.json"));
            if (request is null)
                return null;
            record = new RunRecord
            {
                Id = Path.GetFileName(directory), Stage = request.Stage, Label = request.Stage,
                Name = request.Name, Selection = request.ModelParameters ?? request.Selection, Status = "interrupted"
            };
        }

        var exit = ReadJson<JsonElement>(Path.Combine(directory, "desktop-exit.json"));
        if (record.Status != "completed" && exit.ValueKind == JsonValueKind.Object)
        {
            if (exit.GetProperty("cancelled").GetBoolean())
                record.Status = "cancelled";
            else if (exit.GetProperty("code").GetInt32() != 0)
                record.Status = "failed";
        }
        record.Directory = directory;
        return record;
    }

    private static T? ReadJson<T>(string path)
    {
        try { return File.Exists(path) ? JsonSerializer.Deserialize<T>(File.ReadAllText(path), PipelineClient.Json) : default; }
        catch (IOException) { return default; }
        catch (JsonException) { return default; }
    }

    internal static string? Within(string folder, string relative)
    {
        if (Path.IsPathRooted(relative))
            return null;
        var path = Path.GetFullPath(relative, folder);
        var prefix = Path.TrimEndingDirectorySeparator(folder) + Path.DirectorySeparatorChar;
        return path.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) ? path : null;
    }

    internal static Artifact[] ArtifactsFor(RunRecord run)
    {
        var paths = run.Artifacts.AsEnumerable();
        var work = Path.Combine(run.Directory, "work");
        if (run.Status != "completed" && Directory.Exists(work))
        {
            // An interrupted process can leave readable plots before it writes a final manifest.
            paths = paths.Concat(Directory.EnumerateFiles(work, "*.png", SearchOption.AllDirectories)
                .Select(path => Path.GetRelativePath(run.Directory, path)));
        }
        return paths.Distinct().Select(relative => (relative, path: Within(run.Directory, relative)))
            .Where(item => item.path is not null && File.Exists(item.path))
            .Select(item => new Artifact(item.relative, item.path!)).ToArray();
    }

    internal static bool Comparable(RunRecord x, RunRecord y) =>
        x.Status == "completed" && y.Status == "completed" && x.DatasetHash is not null &&
        x.DatasetHash == y.DatasetHash && x.Summary is { } a && y.Summary is { } b &&
        a.Horizon == b.Horizon && a.Split == b.Split && a.Scale == b.Scale && a.SupportHash == b.SupportHash;
}
