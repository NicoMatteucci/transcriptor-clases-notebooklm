using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Transcriptor de Clases")]
[assembly: AssemblyDescription("Lanzador nativo para Transcriptor de Clases -> NotebookLM")]
[assembly: AssemblyProduct("Transcriptor de Clases -> NotebookLM")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace TranscriptorLauncher
{
    internal static class Program
    {
        private const string AppTitle = "Transcriptor de Clases -> NotebookLM";

        [STAThread]
        private static int Main(string[] args)
        {
            try
            {
                string projectDir = ResolveProjectDirectory();
                if (projectDir == null)
                {
                    MessageBox.Show(
                        "No se encontro 'gui.py' junto al ejecutable.\n\n" +
                        "Asegurate de mantener TranscriptorClases.exe dentro de la carpeta raiz del proyecto.",
                        AppTitle,
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error
                    );
                    return 1;
                }

                string guiPy = Path.Combine(projectDir, "gui.py");
                string venvPythonw = Path.Combine(projectDir, ".venv", "Scripts", "pythonw.exe");
                string venvPython = Path.Combine(projectDir, ".venv", "Scripts", "python.exe");
                string ctkDir = Path.Combine(projectDir, ".venv", "Lib", "site-packages", "customtkinter");

                if (File.Exists(venvPythonw) && File.Exists(venvPython) && Directory.Exists(ctkDir))
                {
                    LaunchGuiDirect(projectDir, venvPythonw, guiPy, args);
                    return 0;
                }

                string fallbackCmd = Path.Combine(projectDir, "transcribir_gui.cmd");
                if (File.Exists(fallbackCmd))
                {
                    LaunchFirstTimeSetup(projectDir, fallbackCmd);
                    return 0;
                }

                MessageBox.Show(
                    "No se encontro el entorno virtual '.venv' (o falta 'customtkinter') y tampoco existe 'transcribir_gui.cmd'.\n\n" +
                    "Crea el entorno con:\n  python -m venv .venv\n  .\\.venv\\Scripts\\pip install -r requirements.txt",
                    AppTitle,
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Warning
                );
                return 1;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "No se pudo iniciar la aplicacion:\n\n" + ex.Message,
                    AppTitle,
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }
        }

        private static string ResolveProjectDirectory()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            if (!string.IsNullOrEmpty(baseDir))
            {
                string trimmed = baseDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
                if (File.Exists(Path.Combine(trimmed, "gui.py")))
                {
                    return trimmed;
                }

                DirectoryInfo parent = Directory.GetParent(trimmed);
                if (parent != null && File.Exists(Path.Combine(parent.FullName, "gui.py")))
                {
                    return parent.FullName;
                }
            }
            return null;
        }

        private static string QuoteArg(string value)
        {
            if (string.IsNullOrEmpty(value))
            {
                return "\"\"";
            }
            if (value.IndexOf(' ') < 0 && value.IndexOf('\t') < 0 && value.IndexOf('"') < 0)
            {
                return value;
            }
            StringBuilder sb = new StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            for (int i = 0; i < value.Length; i++)
            {
                char ch = value[i];
                if (ch == '\\')
                {
                    backslashes++;
                }
                else if (ch == '"')
                {
                    sb.Append('\\', (backslashes * 2) + 1);
                    sb.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0)
                    {
                        sb.Append('\\', backslashes);
                        backslashes = 0;
                    }
                    sb.Append(ch);
                }
            }
            if (backslashes > 0)
            {
                sb.Append('\\', backslashes * 2);
            }
            sb.Append('"');
            return sb.ToString();
        }

        private static void LaunchGuiDirect(string projectDir, string pythonwExe, string guiPy, string[] extraArgs)
        {
            StringBuilder argBuilder = new StringBuilder();
            argBuilder.Append(QuoteArg(guiPy));
            if (extraArgs != null)
            {
                for (int i = 0; i < extraArgs.Length; i++)
                {
                    argBuilder.Append(' ');
                    argBuilder.Append(QuoteArg(extraArgs[i]));
                }
            }

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = pythonwExe;
            psi.Arguments = argBuilder.ToString();
            psi.WorkingDirectory = projectDir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
            psi.EnvironmentVariables["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1";

            Process.Start(psi);
        }

        private static void LaunchFirstTimeSetup(string projectDir, string guiCmdPath)
        {
            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = "cmd.exe";
            psi.Arguments = "/c \"" + guiCmdPath + "\"";
            psi.WorkingDirectory = projectDir;
            psi.UseShellExecute = true;
            psi.WindowStyle = ProcessWindowStyle.Normal;

            Process.Start(psi);
        }
    }
}
