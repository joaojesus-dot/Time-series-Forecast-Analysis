using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;

namespace ForecastDesk;

internal class PipelineClient(string repository, string python, string history)
{
    internal static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        WriteIndented = true
    };

    private Process Create(params string[] args)
    {
        var info = new ProcessStartInfo(python)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = repository,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };
        info.Environment["FORECAST_DESK_HISTORY"] = history;
        info.Environment["MPLBACKEND"] = "Agg";
        foreach (var argument in new[] { "-E", "-s", "-X", "utf8", "-B", "-u", "-m", "python_scripts.desktop" }.Concat(args))
            info.ArgumentList.Add(argument);
        return new Process { StartInfo = info };
    }

    internal async Task<T[]> ReadAsync<T>(params string[] args)
    {
        using var process = Create(args);
        process.Start();
        var output = process.StandardOutput.ReadToEndAsync();
        var errors = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        if (process.ExitCode != 0)
            throw new InvalidOperationException((await errors).Trim());
        return JsonSerializer.Deserialize<T[]>(await output, Json) ?? [];
    }

    internal async Task<int> RunAsync(string request, Action<string> write, CancellationToken cancellation)
    {
        using var process = Create("run", request);
        process.Start();
        using var stop = cancellation.Register(() =>
        {
            try { if (!process.HasExited) process.Kill(entireProcessTree: true); }
            catch (InvalidOperationException) { }
        });

        async Task DrainAsync(StreamReader stream)
        {
            while (await stream.ReadLineAsync().ConfigureAwait(false) is { } line)
                write(line);
        }

        await Task.WhenAll(process.WaitForExitAsync(), DrainAsync(process.StandardOutput), DrainAsync(process.StandardError));
        return process.ExitCode;
    }
}
