# Presentation film hosting and collaboration

The presentation film (`brain.ohrats.party`) is a static WebGL2 site served from the Coolify host with opt-in live hot reload and a presenter sync relay. The source tree lives locally under `video/` (untracked in Git; never commit it).

**Requirement:** automatic two-way synchronization and live collaboration are mandatory whenever working on the presentation site. Keep a Mutagen two-way sync session running so every edit propagates immediately to `/data/vla-brain/site` and collaborator changes pull back cleanly; do not leave edits local-only or overwrite collaborator work with manual `scp`.

## Server layout

- **Host:** Coolify Ubuntu server (`ssh coolify` from the owner's SSH config). The public domain is Cloudflare-proxied for HTTPS only; SSH, SSHFS, and Mutagen connect directly to the server IP.
- **Files:** `/data/vla-brain/` holds `serve.mjs`, `sync.mjs`, and `site/`.
- **Container:** `node:22-alpine` on the `coolify` Docker network, mounting `/data/vla-brain:/app:ro` and running `node serve.mjs 8080 /app/site`.
- **Proxy:** Traefik dynamic config at `/data/coolify/proxy/dynamic/vla-brain.yaml` handles HTTP-to-HTTPS redirect and Let's Encrypt TLS for `brain.ohrats.party`. Do not modify other containers or Traefik files.
- **Caching:** `serve.mjs` serves `.js`, `.html`, `.css`, `.json`, and `.glb` with `Cache-Control: no-cache`. Restart the container only after changing `serve.mjs` or `sync.mjs`.

## URLs and modes

| URL | Purpose |
|---|---|
| `https://brain.ohrats.party/` | Clean presentation view (no hot-reload script). |
| `https://brain.ohrats.party/?dev=1` | Editing view. Connects to `/__dev` (SSE) and reloads on any save under `/data/vla-brain/site` while preserving timeline position (`.glb` assets swap in place). |
| `https://brain.ohrats.party/?present` | Broadcasts playback position and pause state via `/__sync`. |
| `https://brain.ohrats.party/?follow` | Tracks the presenter over `/__sync`. |

## Collaborator access

A dedicated unprivileged Linux user (no `sudo`, no `docker`) has group-write (`g+rwX`, setgid) permissions limited to `/data/vla-brain/site`, with a `~/site` symlink and a disposable Ed25519 key distributed out of band. Never commit private keys or server credentials to this repository.

After saving the key (`chmod 600 <key>`) and adding an SSH host alias `<host>` in `~/.ssh/config` pointing at the server IP:

- **Mount with SSHFS (Linux, or macOS with FUSE-T / macFUSE):**
  ```sh
  mkdir -p ~/site-mount
  sshfs <host>:/data/vla-brain/site ~/site-mount
  ```
- **Two-way sync with Mutagen (recommended on macOS; no FUSE required):**
  ```sh
  brew install mutagen-io/mutagen/mutagen
  mutagen daemon start
  mutagen sync create --name=brain-site ~/site-mount <host>:/data/vla-brain/site
  ```
- **Remote editor:** Connect VS Code or Cursor Remote-SSH to `<host>` and open `/data/vla-brain/site`.

## Owner two-way sync (required)

Keep local `video/site/` automatically synced with `/data/vla-brain/site` while keeping local-only tools (`shot.html`, Forma `.fp` sources) off the server:

```sh
mutagen sync create --name=brain-site \
  --ignore=shot.html --ignore=forma --ignore='._*' --ignore=.DS_Store \
  --default-file-mode-beta=0664 --default-directory-mode-beta=0775 \
  --default-group-beta=<collab-user> \
  ./video/site coolify:/data/vla-brain/site
```

Before editing, confirm the session is connected and `Watching for changes` via `mutagen sync list`, and preview live updates at `https://brain.ohrats.party/?dev=1`. Stop the session only after the presentation with `mutagen sync terminate brain-site`.

## Post-presentation teardown

Revoke collaborator access on the server once the presentation is over:

```sh
ssh coolify "userdel -r <collab-user>"
```
