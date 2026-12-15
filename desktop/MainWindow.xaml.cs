using System.ComponentModel;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Media;
using System.Windows.Media.Imaging;

namespace ForecastDesk;

internal record StageSettings(string DataDir, Dictionary<string, JsonElement>[] Options);

public partial class MainWindow : Window
{
    private static readonly (string Key, string Label)[] ParameterFields =
    [
        ("variant", "Smoothing method"), ("learning_rate", "Learning rate"),
        ("num_layers", "Layers"), ("hidden_units", "Units per layer"),
        ("encoder_dropout", "Encoder dropout"), ("max_steps", "Training steps"),
        ("p", "p · Autoregression"), ("d", "d · Differencing"), ("q", "q · Moving average"),
        ("alpha", "Alpha"), ("beta", "Beta")
    ];

    private RunStore? store;
    private PipelineClient? client;
    private string configuredDataFolder = "";
    private string? dataCache;
    private string? readyDataFolder;
    private RunRecord[] experiments = [];
    private bool updatingComparison;
    private Dictionary<string, JsonElement>[] options = [];
    private Dictionary<string, JsonElement> selection = [];
    private CancellationTokenSource? active;
    private bool loading;
    private bool editingOptions;

    public MainWindow(string[] args)
    {
        InitializeComponent();
        Loaded += async (_, _) => await LoadWorkspaceAsync(args);
    }

    private async Task LoadWorkspaceAsync(string[] args)
    {
        try
        {
            SetLoading(true);
            var repository = Path.GetFullPath(args.FirstOrDefault() ?? FindRepository());
            var explicitDataFolder = args.ElementAtOrDefault(2);
            configuredDataFolder = Path.GetFullPath(explicitDataFolder ?? Path.Combine(repository, "data"));
            var bundledPython = Path.Combine(repository, "runtime", "python.exe");
            var bundled = File.Exists(bundledPython);
            var python = args.ElementAtOrDefault(1) ?? (bundled ? bundledPython :
                Path.Combine(repository, ".venv-models-cpu", "Scripts", "python.exe"));
            var historyFolder = bundled
                ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "BoilerForecastLab", "history")
                : Path.Combine(repository, "outputs", "chinese_boiler_dataset", "history", "desktop");

            if (!bundled && explicitDataFolder is null)
                dataCache = Path.Combine(Path.GetDirectoryName(historyFolder)!, "desktop-inputs");

            store = new RunStore(repository, historyFolder);
            RefreshHistory();

            if (!File.Exists(python))
                throw new InvalidOperationException("The experiment runtime is missing. To run models, extract the complete Windows package.");

            var connection = new PipelineClient(repository, Path.GetFullPath(python), historyFolder);
            var stages = await connection.ReadAsync<Stage>("catalog");
            client = connection;
            // Keep historical screening and comparative reports in Results. The lab runs one model at a time.
            StagePicker.ItemsSource = stages.Where(stage => stage.Manual ||
                stage.Id is "stage_0_preprocessing" or "stage_5_replay").ToArray();
            StatusLine.Text = "Choose a saved run to review, or create an experiment in Run.";
        }
        catch (Exception error) { ShowError(error); }
        finally { SetLoading(false); }

    }

    private static string FindRepository()
    {
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
            if (File.Exists(Path.Combine(folder.FullName, "python_scripts", "orchestrator.py")))
                return folder.FullName;
        throw new InvalidOperationException("The project files are missing. Extract the complete Windows package.");
    }

    private async void StageChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsLoaded || StagePicker.SelectedItem is not Stage stage || client is null)
            return;

        readyDataFolder = null;
        options = [];
        selection = [];
        Parameters.Children.Clear();
        ProtocolNote.Text = stage.Manual ? $"{stage.Protocol} · 1-minute data" : "";

        try
        {
            SetLoading(true);
            SetRunStatus(stage.Manual ? "Preparing data and loading model settings…" : "Checking stage data…");
            string[] args = ["stage-settings", stage.Id, configuredDataFolder];
            if (dataCache is not null)
                args = [.. args, "--data-cache", dataCache];
            var settings = (await client.ReadAsync<StageSettings>(args)).Single();
            options = settings.Options;
            if (stage.Manual)
            {
                if (options.Length == 0)
                    throw new InvalidOperationException("No valid configurations were found for this stage.");
                BuildFields();
            }
            readyDataFolder = settings.DataDir;
            SetRunStatus(stage.Manual ? "Name the run and choose a model configuration." : "Name the run to start this stage.");
        }
        catch (Exception error) { ShowError(error); }
        finally { SetLoading(false); }
    }

    private void RunNameChanged(object sender, TextChangedEventArgs e)
    {
        if (IsLoaded)
            UpdateActions();
    }


    private void BuildFields()
    {
        editingOptions = true;
        try
        {
            Parameters.Children.Clear();
            var available = options.AsEnumerable();
            var picked = new Dictionary<string, JsonElement>();
            foreach (var (key, label) in ParameterFields)
            {
                var values = available.Where(option => option.ContainsKey(key))
                    .Select(option => option[key]).DistinctBy(FormatValue).ToArray();
                if (values.Length == 0)
                    continue;

                var picker = new ComboBox { ItemsSource = values.Select(FormatValue).ToArray(), IsEnabled = values.Length > 1 };
                System.Windows.Automation.AutomationProperties.SetName(picker, label);
                var index = selection.TryGetValue(key, out var previous)
                    ? Array.FindIndex(values, value => FormatValue(value) == FormatValue(previous)) : -1;
                picker.SelectedIndex = Math.Max(index, 0);
                var chosen = values[picker.SelectedIndex];
                picked.Add(key, chosen);
                available = available.Where(option => option.TryGetValue(key, out var value) &&
                    FormatValue(value) == FormatValue(chosen)).ToArray();
                picker.SelectionChanged += (_, _) =>
                {
                    if (!editingOptions && picker.SelectedIndex >= 0)
                    {
                        selection[key] = values[picker.SelectedIndex];
                        BuildFields();
                    }
                };
                var field = new StackPanel { Margin = new Thickness(0, 0, 10, 0) };
                field.Children.Add(new TextBlock { Text = label });
                field.Children.Add(picker);
                Parameters.Children.Add(field);
            }
            selection = picked;
        }
        finally { editingOptions = false; }
    }

    private async void StartClicked(object sender, RoutedEventArgs e)
    {
        if (!RunButton.IsEnabled || StagePicker.SelectedItem is not Stage stage || store is null ||
            client is null || readyDataFolder is null)
            return;

        string? directory = null;
        try
        {
            var runTitle = RunName.Text.Trim();
            var request = new RunRequest(stage.Id, readyDataFolder, "cpu", null, [], runTitle,
                stage.Manual ? new(selection) : null);
            var path = store.CreateRequest(request);
            directory = Path.GetDirectoryName(path)!;
            active = new CancellationTokenSource();
            UpdateActions();
            LiveLog.Clear();
            SetRunStatus($"Running {runTitle}…", showLog: true);

            using var log = new StreamWriter(Path.Combine(directory, "run.log")) { AutoFlush = true };
            var exitCode = await client.RunAsync(path, line =>
            {
                lock (log)
                    log.WriteLine(line);
                Dispatcher.BeginInvoke(() => AppendLog(line));
            }, active.Token);
            var cancelled = active.IsCancellationRequested && exitCode != 0;
            RunStore.RecordExit(directory, exitCode, cancelled);
            RefreshHistory(exitCode == 0 ? Path.GetFileName(directory) : null);
            if (exitCode == 0)
                RunName.Clear();
            var status = (exitCode, cancelled) switch
            {
                (0, _) => $"{runTitle} completed. Open Results or Compare to review it.",
                (_, true) => "Run cancelled. The log remains available.",
                _ => RunStore.ReadRun(directory)?.Error ?? "The stage stopped with an error."
            };
            SetRunStatus(status, error: exitCode != 0 && !cancelled, showLog: true);
        }
        catch (Exception error)
        {
            if (directory is not null)
                RunStore.RecordExit(directory, 1, false);
            ShowError(error);
        }
        finally
        {
            active?.Dispose();
            active = null;
            UpdateActions();
        }
    }


    private void AppendLog(string line)
    {
        if (LiveLog.Text.Length > 300_000)
            LiveLog.Text = LiveLog.Text[^150_000..];
        LiveLog.AppendText(line + Environment.NewLine);
        LiveLog.ScrollToEnd();
    }

    private void CancelClicked(object sender, RoutedEventArgs e)
    {
        if (active is not null)
        {
            active.Cancel();
            CancelButton.IsEnabled = false;
            SetRunStatus("Stopping the active process…", showLog: true);
        }
    }

    private void WindowClosing(object? sender, CancelEventArgs e)
    {
        if (active is null)
            return;
        e.Cancel = true;
        StatusLine.Text = "Wait for the current run or cancel it before closing this window.";
    }

    private void SetLoading(bool value)
    {
        loading = value;
        UpdateActions();
    }

    private void UpdateActions()
    {
        var idle = active is null && !loading;
        var stage = StagePicker.SelectedItem as Stage;
        StagePicker.IsEnabled = idle && client is not null;
        RunName.IsEnabled = idle && stage is not null;
        Parameters.IsEnabled = idle;
        RunButton.IsEnabled = idle && client is not null && stage is not null && readyDataFolder is not null &&
            !string.IsNullOrWhiteSpace(RunName.Text) && (!stage.Manual || selection.Count > 0);
        RunButton.Content = stage is { Manual: true } ? "Run one configuration" : "Run stage";
        CancelButton.IsEnabled = active is { IsCancellationRequested: false };
        RunProgress.Visibility = idle ? Visibility.Collapsed : Visibility.Visible;
        RunProgress.IsIndeterminate = !idle;
    }

    private void RefreshClicked(object sender, RoutedEventArgs e) => RefreshHistory();

    private void RefreshHistory(string? preferred = null)
    {
        if (store is null)
            return;
        preferred ??= (HistoryPicker.SelectedItem as RunRecord)?.Id;
        var left = (CompareLeft.SelectedItem as RunRecord)?.Id;
        var right = (CompareRight.SelectedItem as RunRecord)?.Id;
        var completed = store.Read().Where(run => run.Status == "completed").ToArray();
        HistoryPicker.ItemsSource = completed;
        HistoryPicker.SelectedItem = completed.FirstOrDefault(run => run.Id == preferred)
            ?? completed.FirstOrDefault(run => run.Id == "portfolio-final") ?? completed.FirstOrDefault();
        experiments = completed.Where(run => run.Summary is not null).ToArray();
        updatingComparison = true;
        try
        {
            CompareLeft.ItemsSource = experiments;
            CompareLeft.SelectedItem = experiments.FirstOrDefault(run => run.Id == left) ?? experiments.FirstOrDefault();
            SetRightChoices(right);
        }
        finally { updatingComparison = false; }
        RenderComparison();
    }

    private void SetRightChoices(string? preferred)
    {
        var left = CompareLeft.SelectedItem as RunRecord;
        var choices = experiments.Where(run => run.Id != left?.Id).ToArray();
        CompareRight.ItemsSource = choices;
        CompareRight.SelectedItem = choices.FirstOrDefault(run => run.Id == preferred) ?? choices.FirstOrDefault();
    }

    private void HistoryChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsLoaded)
            return;

        var run = HistoryPicker.SelectedItem as RunRecord;
        var results = run is null ? [] : RunStore.ArtifactsFor(run).Select(FriendlyName).ToArray();
        RunDetails.Text = run is null ? "No completed runs are available." : Details(run);
        Charts.ItemsSource = results.Where(artifact => IsChart(artifact.Path)).ToArray();
        Charts.SelectedIndex = Charts.Items.Count > 0 ? 0 : -1;
        if (Charts.SelectedIndex < 0)
            ChartPreview.Source = null;

        Reports.ItemsSource = results.Where(artifact =>
            string.Equals(Path.GetExtension(artifact.Path), ".md", StringComparison.OrdinalIgnoreCase)).ToArray();
        Reports.SelectedIndex = Reports.Items.Count > 0 ? 0 : -1;
        if (Reports.SelectedIndex < 0)
            ReportPreview.Document = ReportMessage("This run has no Markdown reports.");
    }

    private void ReportChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsLoaded || Reports.SelectedItem is not Artifact report)
            return;
        try
        {
            ReportPreview.Document = new MdXaml.Markdown().Transform(File.ReadAllText(report.Path));
        }
        catch (IOException)
        {
            ReportPreview.Document = ReportMessage("The saved Markdown report could not be read.");
        }
    }

    private static FlowDocument ReportMessage(string message) => new(new Paragraph(new Run(message)));


    private void ChartChanged(object sender, SelectionChangedEventArgs e)
    {
        if (IsLoaded)
            ChartPreview.Source = LoadImage((Charts.SelectedItem as Artifact)?.Path);
    }

    private static Artifact FriendlyName(Artifact artifact) =>
        new(Path.GetFileName(artifact.Name).Replace('_', ' '), artifact.Path);

    private static bool IsChart(string path) => Path.GetExtension(path).Equals(".png", StringComparison.OrdinalIgnoreCase);

    private static BitmapImage? LoadImage(string? path)
    {
        if (path is null)
            return null;
        try
        {
            using var stream = File.OpenRead(path);
            var image = new BitmapImage();
            image.BeginInit();
            image.CacheOption = BitmapCacheOption.OnLoad;
            image.StreamSource = stream;
            image.EndInit();
            return image;
        }
        catch (IOException) { return null; }
        catch (NotSupportedException) { return null; }
        catch (FileFormatException) { return null; }
    }

    private void ComparisonChanged(object sender, SelectionChangedEventArgs e)
    {
        if (!IsLoaded || updatingComparison)
            return;
        if (ReferenceEquals(sender, CompareLeft))
        {
            updatingComparison = true;
            try { SetRightChoices((CompareRight.SelectedItem as RunRecord)?.Id); }
            finally { updatingComparison = false; }
        }
        RenderComparison();
    }

    private void RenderComparison()
    {
        var hasPair = CompareLeft.SelectedItem is RunRecord && CompareRight.SelectedItem is RunRecord;
        CompareEmpty.Visibility = hasPair ? Visibility.Collapsed : Visibility.Visible;
        CompareSelection.Visibility = CompareDetails.Visibility = hasPair ? Visibility.Visible : Visibility.Collapsed;

        if (CompareLeft.SelectedItem is not RunRecord left || CompareRight.SelectedItem is not RunRecord right)
        {
            ComparisonNote.Text = "";
            CompareEmptyText.Text = experiments.Length == 1
                ? $"“{experiments[0].DisplayName}” is ready. Complete one more experiment to compare the scores."
                : "Complete two experiments to compare their scores here.";
            LeftChart.Source = RightChart.Source = null;
            return;
        }

        LeftDetails.Text = Details(left);
        RightDetails.Text = Details(right);
        LeftChart.Source = ComparisonChart(left);
        RightChart.Source = ComparisonChart(right);

        ComparisonNote.Text = RunStore.Comparable(left, right)
            ? "Same evaluation basis · Right minus left · " + string.Join(" · ", new[] { "mae", "rmse", "r2" }.Select(key =>
                $"{key.ToUpperInvariant()} {FormatMetric(right.Summary!.Metrics.GetValueOrDefault(key) -
                                                          left.Summary!.Metrics.GetValueOrDefault(key))}"))
            : "Evaluation conditions differ. Scores are shown separately.";
    }

    private static BitmapImage? ComparisonChart(RunRecord? run)
    {
        if (run is null)
            return null;
        var charts = RunStore.ArtifactsFor(run).Where(artifact => IsChart(artifact.Path)).ToArray();
        var chart = charts.FirstOrDefault(artifact => artifact.Name.Contains("forecast", StringComparison.OrdinalIgnoreCase))
            ?? charts.FirstOrDefault();
        return LoadImage(chart?.Path);
    }

    private static string Details(RunRecord run)
    {
        var details = new List<string> { $"{run.DisplayName} · {run.Label}" };
        if (run.Selection is not null)
            details.Add(string.Join(" · ", run.Selection.Select(entry => $"{entry.Key.Replace('_', ' ')} {FormatValue(entry.Value)}")));
        if (run.Summary is { } summary)
        {
            details.Add($"{summary.Observations} observations · {summary.Horizon} · {summary.Scale}");
            details.Add(string.Join(" · ", summary.Metrics.Select(metric =>
                $"{metric.Key.ToUpperInvariant()} {FormatMetric(metric.Value)}")));
        }
        if (!string.IsNullOrWhiteSpace(run.Error))
            details.Add(run.Error);
        return string.Join(Environment.NewLine, details);
    }

    private static string FormatMetric(double? value) => value?.ToString("G5", CultureInfo.InvariantCulture) ?? "—";
    private static string FormatValue(JsonElement value) =>
        value.ValueKind == JsonValueKind.String ? value.GetString()!.Replace('_', ' ') : value.GetRawText();

    private void OpenLiveLog(object sender, RoutedEventArgs e) => WorkspaceTabs.SelectedItem = LogTab;
    private void OpenRun(object sender, RoutedEventArgs e) => WorkspaceTabs.SelectedItem = RunTab;

    private void SetRunStatus(string message, bool error = false, bool showLog = false)
    {
        RunStatus.Text = StatusLine.Text = message;
        RunStatus.Foreground = error ? Brushes.DarkRed : (Brush)FindResource("Ink");
        RunLogButton.Visibility = showLog ? Visibility.Visible : Visibility.Collapsed;
    }

    private void ShowError(Exception error)
    {
        SetRunStatus(error.Message.Split('\n', StringSplitOptions.RemoveEmptyEntries).LastOrDefault()?.Trim()
            ?? "The operation failed.", error: true, showLog: true);
        AppendLog(error.Message);
    }
}
