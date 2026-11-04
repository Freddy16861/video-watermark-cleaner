// Fremover.exe: starts the bundled Python (runtime\pythonw.exe -m watermark_cleaner.desktop)
// and exits. Compiled by scripts/build_release.py with the C# compiler that ships with Windows
// (.NET Framework 4), so building the release downloads nothing.
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("Fremover")]
[assembly: AssemblyProduct("Fremover")]
[assembly: AssemblyDescription("Fremover watermark remover")]
[assembly: AssemblyVersion("@VERSION@.0")]
[assembly: AssemblyFileVersion("@VERSION@.0")]

static class Launcher
{
    [STAThread]
    static int Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, "runtime", "pythonw.exe");
        string app = Path.Combine(root, "app");
        if (!File.Exists(python) || !Directory.Exists(app))
        {
            MessageBox.Show(
                "找不到 Fremover 的运行文件。请把压缩包完整解压到一个文件夹，再双击里面的 Fremover.exe。\n\n" +
                "Fremover's files are missing. Extract the whole zip to a folder, then run Fremover.exe from there.",
                "Fremover", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        var start = new ProcessStartInfo(python, "-s -m watermark_cleaner.desktop");
        start.UseShellExecute = false;
        start.WorkingDirectory = root;
        start.EnvironmentVariables["PYTHONPATH"] = app;
        start.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        start.EnvironmentVariables["PYTHONUTF8"] = "1";
        start.EnvironmentVariables.Remove("PYTHONHOME");
        start.EnvironmentVariables.Remove("WMC_HOME");
        start.EnvironmentVariables.Remove("WMC_EDITION");
        try
        {
            Process.Start(start);
        }
        catch (Exception e)
        {
            MessageBox.Show("Fremover 启动失败 / failed to start:\n" + e.Message, "Fremover",
                MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        return 0;
    }
}
