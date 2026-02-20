# How to Connect

To access Asimov, you must pass through the **Calypso** proxy.

## 1. SSH Configuration
Simplify your login by editing your local `~/.ssh/config` file:

```bash
Host asimov
    Hostname asimov-lms.polytechnique.fr
    User <your_username>
    ForwardAgent yes
    ForwardX11 yes
    ForwardX11Trusted yes
    ServerAliveInterval 20
    ProxyCommand ssh -q calypso -W %h:%p
```

## 2. Accessing the Cluster

Once configured, simply run:

```bash
ssh asimov
```

## 3. Security

Upon your first login, change your default password:

```bash
passwd
```

## 4. File Transfer

The following table displays command to copy a local file (in current directory) to a destination folder in the remote (`Asimov` machine) and the other way around.

| Direction | Command |
| --- | --- |
| **Local → Asimov** | `scp local_file.txt asimov:/path/to/destination/` |
| **Asimov → Local** | `scp asimov:/path/to/remote_file.txt .` |