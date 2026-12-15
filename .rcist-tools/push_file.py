#!/usr/bin/env python3
"""usage: push_file.py <local> <remote> <password> — SFTP uploader for the autodl box."""
import sys
import paramiko

local, remote, pw = sys.argv[1], sys.argv[2], sys.argv[3]
t = paramiko.Transport(("198.18.0.108", 22931))
t.connect(username="root", password=pw)
sftp = paramiko.SFTPClient.from_transport(t)
sftp.put(local, remote)
info = sftp.stat(remote)
print(info.st_size, remote)
sftp.close()
t.close()
