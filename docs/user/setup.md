# Install

You install two things: **uv**, a small program that downloads and runs Python
for you, and **aq_forecasting** itself. You type a few commands into a
*terminal* (a window where you type commands). Copy each command with the copy
button and paste it.

## 1. Open a terminal

=== "Windows"
    Press the **Windows** key, type `PowerShell` and press **Enter**.

=== "macOS"
    Press **Cmd + Space**, type `Terminal` and press **Enter**.

=== "Linux"
    Press **Ctrl + Alt + T**, or open *Terminal* from your applications.

## 2. Install uv

=== "Windows"
    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

=== "macOS and Linux"
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

Close the terminal and open a new one, so it finds `uv`. Check it with:

```bash
uv --version
```

## 3. Download aq_forecasting

Go to the [project page on GitHub](https://github.com/multiRH/aq_forecasting),
click the green **Code** button, then **Download ZIP**. Unzip it into a folder
you can find again, for example `Documents/aq_forecasting`.

If you use git, you can clone it instead:

```bash
git clone https://github.com/multiRH/aq_forecasting.git
```

## 4. Install the tool

In the terminal, go to the folder and let uv install everything (Python
included). The first run downloads several hundred MB (PyTorch and other libraries) and takes a few minutes.

```bash
cd Documents/aq_forecasting
uv sync
```

## 5. Check the installation

```bash
uv run aq-forecasting --help
```

You should see the list of options of `aq-forecasting`. If you do, the
installation works.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| `uv` is not recognised | Close the terminal, open a new one and try again. |
| `No such file or directory` after `cd` | Check the folder name; on Windows use `cd $HOME\Documents\aq_forecasting`. |
| Anything else | Open an [issue on GitHub](https://github.com/multiRH/aq_forecasting/issues) and paste the message you see. |

## Update to a new version

Download the new ZIP (or run `git pull` in the folder), then run `uv sync` again.
