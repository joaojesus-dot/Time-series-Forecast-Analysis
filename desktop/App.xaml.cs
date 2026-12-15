using System.Windows;

namespace ForecastDesk;

public partial class App : Application
{
    protected override void OnStartup(StartupEventArgs args)
    {
        base.OnStartup(args);
        new MainWindow(args.Args).Show();
    }
}
