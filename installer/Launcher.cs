// Windows launcher for the Git distribution: runs launch_source.py like RGBMoCap.cmd,
// without a console window. Built into RGBMoCap.exe by tools/build_launcher.py.
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Windows.Forms;

static class RGBMoCapLauncher
{
    [STAThread]
    static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, "runtime", "python.exe");
        string script = Path.Combine(root, "launch_source.py");
        if (!File.Exists(python))
        {
            MessageBox.Show("RGB MoCap is not installed. Run install.cmd first.", "RGB MoCap",
                MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }

        string logPath = Path.Combine(root, "RGBMoCap-launcher.log");
        var info = new ProcessStartInfo(python)
        {
            Arguments = "-I -X utf8 -u -B " + Quote(script) + string.Concat(args.Select(a => " " + Quote(a))),
            WorkingDirectory = root,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };

        int exitCode;
        using (var log = new StreamWriter(logPath, false, new UTF8Encoding(false)) { AutoFlush = true })
        using (var process = new Process { StartInfo = info })
        {
            object gate = new object();
            DataReceivedEventHandler write = (s, e) => { if (e.Data != null) lock (gate) log.WriteLine(e.Data); };
            process.OutputDataReceived += write;
            process.ErrorDataReceived += write;
            process.Start();
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            process.WaitForExit();
            exitCode = process.ExitCode;
        }

        if (exitCode != 0)
        {
            string[] lines = File.ReadAllLines(logPath, Encoding.UTF8);
            string tail = string.Join(Environment.NewLine, lines.Skip(Math.Max(0, lines.Length - 15)));
            MessageBox.Show("RGB MoCap exited with code " + exitCode + "." + Environment.NewLine + Environment.NewLine
                + tail + Environment.NewLine + Environment.NewLine + "Full log: " + logPath,
                "RGB MoCap", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        return exitCode;
    }

    static string Quote(string value)
    {
        if (value.Length > 0 && value.IndexOfAny(new[] { ' ', '\t', '"' }) < 0) return value;
        var sb = new StringBuilder("\"");
        int slashes = 0;
        foreach (char c in value)
        {
            if (c == '\\') { slashes++; continue; }
            if (c == '"') sb.Append('\\', slashes * 2 + 1);
            else sb.Append('\\', slashes);
            slashes = 0;
            sb.Append(c);
        }
        sb.Append('\\', slashes * 2).Append('"');
        return sb.ToString();
    }
}
