// Windows launcher for the Git distribution: runs launch_source.py like RGBMoCap.cmd,
// without a console window. Built into RGBMoCap.exe by tools/build_launcher.py.
using System;
using System.Collections.Generic;
using System.ComponentModel;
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
        StreamWriter log = OpenLog(logPath);
        if (log == null)
        {
            logPath = Path.Combine(root, "RGBMoCap-launcher-" + Guid.NewGuid().ToString("N") + ".log");
            log = OpenLog(logPath);
        }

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

        var tail = new Queue<string>();
        object gate = new object();
        Action<string> record = line =>
        {
            lock (gate)
            {
                if (tail.Count == 15) tail.Dequeue();
                tail.Enqueue(line);
                if (log == null) return;
                try { log.WriteLine(line); }
                catch (IOException)
                {
                    CloseLog(log);
                    log = null;
                }
            }
        };

        try
        {
            using (var process = new Process { StartInfo = info })
            {
                DataReceivedEventHandler write = (s, e) => { if (e.Data != null) record(e.Data); };
                process.OutputDataReceived += write;
                process.ErrorDataReceived += write;
                try
                {
                    process.Start();
                }
                catch (Win32Exception error)
                {
                    record(error.Message);
                    ShowError("RGB MoCap could not start its Python runtime. Try running install.cmd again.",
                        tail, log == null ? null : logPath);
                    return 1;
                }
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();
                process.WaitForExit();
                if (process.ExitCode != 0)
                    ShowError("RGB MoCap exited with code " + process.ExitCode + ".",
                        tail, log == null ? null : logPath);
                return process.ExitCode;
            }
        }
        finally
        {
            CloseLog(log);
        }
    }

    static StreamWriter OpenLog(string path)
    {
        StreamWriter writer = null;
        try
        {
            writer = new StreamWriter(path, false, new UTF8Encoding(false));
            writer.AutoFlush = true;
            return writer;
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
        CloseLog(writer);
        return null;
    }

    static void CloseLog(StreamWriter log)
    {
        if (log == null) return;
        try { log.Dispose(); }
        catch (IOException) { }
    }

    static void ShowError(string summary, IEnumerable<string> tail, string logPath)
    {
        string details = string.Join(Environment.NewLine, tail);
        string recovery = logPath == null
            ? "The log file is unavailable. Run RGBMoCap.cmd to see the console output."
            : "Full log" + Environment.NewLine + logPath;
        string paragraph = Environment.NewLine + Environment.NewLine;
        MessageBox.Show(summary + paragraph + details + paragraph + recovery, "RGB MoCap",
            MessageBoxButtons.OK, MessageBoxIcon.Error);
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
