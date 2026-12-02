#!/usr/bin/env python3
"""
Robot launcher: a window with one button per program in config/programs.yaml.
Clicking a button opens a new terminal that sources ROS 2 and the workspace and
runs that program's command. Stop it with Ctrl+C in that terminal; the terminal
stays open afterward so you can read the output.

Run:
    ros2 run robot_launcher launcher
    ros2 run robot_launcher launcher --config /path/to/other_programs.yaml
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import yaml


def default_config_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('robot_launcher'), 'config', 'programs.yaml')
    except Exception:  # noqa: BLE001  (not installed: use the source tree)
        return os.path.join(os.path.dirname(__file__), '..', 'config', 'programs.yaml')


def load_config(path):
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    programs = data.get('programs') or []
    for p in programs:
        if 'name' not in p or 'command' not in p:
            raise ValueError(f"Every program needs 'name' and 'command': {p}")
    wifi = data.get('wifi') or {}
    for m in wifi.get('modes') or []:
        if 'name' not in m or 'connection' not in m:
            raise ValueError(f"Every wifi mode needs 'name' and 'connection': {m}")
    return data.get('source', []), data.get('terminal', 'auto'), programs, wifi


# ---------------------------------------------------------------- Wi-Fi helpers

WIFI_LOG = os.path.expanduser('~/.cache/robot_launcher/wifi_switch.log')
POLKIT_FILE = '50-robot-launcher-wifi.pkla'
NM = 'org.freedesktop.NetworkManager.'


def nmcli(*args, timeout=5):
    """Run nmcli in terse mode; return stdout lines, or None if nmcli failed."""
    try:
        r = subprocess.run(['nmcli', '-t', *args], capture_output=True, text=True,
                           timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.splitlines() if r.returncode == 0 else None


def nmcli_fields(*args):
    """nmcli -t key:value output as a dict (first value per key)."""
    fields = {}
    for line in nmcli(*args) or []:
        key, _, value = line.partition(':')
        fields.setdefault(key.split('[')[0], value)
    return fields


def wifi_status(interface):
    """(active connection name or None, IPv4 address or None) for the interface."""
    f = nmcli_fields('-f', 'GENERAL.CONNECTION,IP4.ADDRESS', 'device', 'show', interface)
    conn = f.get('GENERAL.CONNECTION') or None
    ip = (f.get('IP4.ADDRESS') or '').split('/')[0] or None
    return (None if conn == '--' else conn), ip


def missing_wifi_permissions(connection):
    """NetworkManager permissions this user lacks (without a password) to bring up `connection`."""
    perms = nmcli_fields('-f', 'PERMISSION,VALUE', 'general', 'permissions')
    needed = ['network-control']
    if nmcli_fields('-f', '802-11-wireless.mode', 'connection', 'show', 'id',
                    connection).get('802-11-wireless.mode') == 'ap':
        needed.append('wifi.share.protected')   # starting a hotspot
    return [p for p in needed if perms.get(NM + p) != 'yes']


def polkit_file_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('robot_launcher'), 'polkit', POLKIT_FILE)
    except Exception:  # noqa: BLE001
        return os.path.join(os.path.dirname(__file__), '..', 'polkit', POLKIT_FILE)


def switch_script(interface, target, fallback):
    """Bash that brings up `target`, or goes back to `fallback` if that fails."""
    q = shlex.quote
    lines = [f'echo "== $(date) switching {interface} to {target}"',
             f'nmcli connection up id {q(target)} ifname {q(interface)} && exit 0']
    if fallback and fallback != target:
        lines += [f'echo "!! {target} failed; going back to {fallback}"',
                  f'nmcli connection up id {q(fallback)} ifname {q(interface)}']
    lines.append('exit 1')
    return '\n'.join(lines)


def pick_terminal(preference):
    """Return the terminal program to use."""
    if preference and preference != 'auto':
        return preference
    over_ssh = bool(os.environ.get('SSH_CONNECTION'))
    # gnome-terminal usually can't open windows over ssh -X; xterm can.
    order = ['xterm', 'gnome-terminal'] if over_ssh else ['gnome-terminal', 'xterm']
    for term in order + ['x-terminal-emulator']:
        if shutil.which(term):
            return term
    return None


def shell_script(source_files, command):
    """The bash commands the new terminal runs."""
    lines = []
    for f in source_files:
        f = os.path.expanduser(f)
        lines.append(f'source {shlex.quote(f)} || echo "!! could not source {f}"')
    lines.append(f'echo "$ {command}"')
    lines.append(command)
    lines.append('echo; echo "[finished; this terminal stays open]"')
    lines.append('exec bash')          # keep the window open after the program ends
    return '\n'.join(lines)


def terminal_command(terminal, title, script):
    name = os.path.basename(terminal)
    if name == 'gnome-terminal':
        return [terminal, '--title', title, '--', 'bash', '-c', script]
    if name == 'xterm':
        return [terminal, '-T', title, '-geometry', '120x35', '-e', 'bash', '-c', script]
    return [terminal, '-T', title, '-e', 'bash', '-c', script]   # x-terminal-emulator


class LauncherApp:
    def __init__(self, root, config_path):
        self.root = root
        root.title('Robot Launcher')
        try:
            self.source, terminal_pref, self.programs, self.wifi = load_config(config_path)
        except Exception as e:  # noqa: BLE001
            messagebox.showerror('Robot Launcher', f"Could not read {config_path}:\n\n{e}")
            root.destroy()
            return
        self.terminal = pick_terminal(terminal_pref)

        frame = ttk.Frame(root, padding=14)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='Ros2 Package Launcher', font=('TkDefaultFont', 15, 'bold')).pack(anchor='w')

        for prog in self.programs:
            b = ttk.Button(frame, text=prog['name'], command=lambda p=prog: self.launch(p))
            b.pack(fill='x', pady=3, ipady=6)
            if prog.get('description'):
                ttk.Label(frame, text=prog['description'], foreground='#666',
                          wraplength=380).pack(anchor='w', pady=(0, 6))

        if not self.programs:
            ttk.Label(frame, text=f'No programs in {config_path}').pack(anchor='w')
        ttk.Label(frame, text=f'Terminal: {self.terminal or "none found"}',
                  foreground='#999').pack(anchor='w', pady=(10, 0))

        if self.wifi.get('modes'):
            self.build_wifi_panel(frame)

    # ------------------------------------------------------------ Wi-Fi panel

    def build_wifi_panel(self, parent):
        self.wifi_iface = self.wifi.get('interface', 'wlan0')
        self.switch_proc = None
        ttk.Separator(parent).pack(fill='x', pady=(14, 8))
        ttk.Label(parent, text='Wi-Fi mode', font=('TkDefaultFont', 13, 'bold')).pack(anchor='w')
        self.wifi_label = ttk.Label(parent, text='checking...', wraplength=380)
        self.wifi_label.pack(anchor='w', pady=(2, 6))
        self.wifi_buttons = []
        for mode in self.wifi['modes']:
            b = ttk.Button(parent, text=mode['name'],
                           command=lambda m=mode: self.switch_wifi(m))
            b.pack(fill='x', pady=3, ipady=4)
            self.wifi_buttons.append((b, mode))
            if mode.get('description'):
                ttk.Label(parent, text=mode['description'], foreground='#666',
                          wraplength=380).pack(anchor='w', pady=(0, 6))
        self.refresh_wifi()

    def refresh_wifi(self):
        if self.switch_proc is None:
            conn, ip = wifi_status(self.wifi_iface)
            if conn:
                text = f'{self.wifi_iface}: {conn}' + (f'  ({ip})' if ip else '')
            else:
                text = f'{self.wifi_iface}: not connected'
            self.wifi_label.config(text=text, foreground='')
            for b, mode in self.wifi_buttons:
                active = mode['connection'] == conn
                b.config(text=mode['name'] + ('  ✓ active' if active else ''),
                         state='disabled' if active else 'normal')
        self.root.after(3000, self.refresh_wifi)

    def switch_wifi(self, mode):
        target = mode['connection']
        missing = missing_wifi_permissions(target)
        if missing:
            messagebox.showerror(
                'Wi-Fi mode',
                f"This user isn't allowed to switch Wi-Fi without a password "
                f"(missing: {', '.join(missing)}).\n\nAllow it once, in a terminal on the robot:\n\n"
                f"sudo cp {polkit_file_path()} /etc/polkit-1/localauthority/50-local.d/")
            return

        current, _ = wifi_status(self.wifi_iface)
        warning = (f"Switch {self.wifi_iface} from {current or 'nothing'} to {mode['name']} "
                   f"({target})?\n\nEveryone connected to the robot over Wi-Fi will be "
                   f"disconnected.")
        if os.environ.get('SSH_CONNECTION'):
            warning += ' That includes this window if you opened it over ssh.'
        if mode.get('reconnect'):
            warning += f"\n\nTo reconnect: {mode['reconnect']}"
        if current:
            warning += f'\n\nIf {target} fails to come up, the robot goes back to {current}.'
        if not messagebox.askyesno('Wi-Fi mode', warning, icon='warning'):
            return

        os.makedirs(os.path.dirname(WIFI_LOG), exist_ok=True)
        self.switch_start = os.path.getsize(WIFI_LOG) if os.path.exists(WIFI_LOG) else 0
        # Own session + log file, so the switch (and the fall back) still finish if
        # this window goes away when the network drops.
        with open(WIFI_LOG, 'a') as log:
            self.switch_proc = subprocess.Popen(
                ['bash', '-c', switch_script(self.wifi_iface, target, current)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        self.wifi_label.config(text=f'Switching to {mode["name"]}...', foreground='#b60')
        for b, _ in self.wifi_buttons:
            b.config(state='disabled')
        self.root.after(500, self.check_switch, mode)

    def check_switch(self, mode):
        if self.switch_proc.poll() is None:
            self.root.after(500, self.check_switch, mode)
            return
        failed = self.switch_proc.returncode != 0
        self.switch_proc = None
        if failed:
            with open(WIFI_LOG) as f:
                f.seek(self.switch_start)
                output = f.read().strip()
            messagebox.showerror('Wi-Fi mode', f"Couldn't switch to {mode['name']}.\n\n"
                                               f"{output[-1500:]}\n\nLog: {WIFI_LOG}")

    def launch(self, prog):
        if not self.terminal:
            messagebox.showerror('Robot Launcher',
                                 'No terminal program found. Install one: sudo apt install xterm')
            return
        cmd = terminal_command(self.terminal, prog['name'],
                               shell_script(self.source, prog['command']))
        try:
            subprocess.Popen(cmd, start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            messagebox.showerror('Robot Launcher', f'Could not open {self.terminal}:\n\n{e}')


def main(args=None):
    parser = argparse.ArgumentParser(description='Robot launcher')
    parser.add_argument('--config', default=default_config_path())
    opts, _ = parser.parse_known_args(args if args is not None else sys.argv[1:])
    root = tk.Tk()
    LauncherApp(root, os.path.abspath(opts.config))
    root.mainloop()


if __name__ == '__main__':
    main()