# Dedicated Galaxy 25.0+ Server for Focaloop 0.5.0

This directory provides a standalone Galaxy `25.0+` configuration serving all eight maintained Focaloop `0.5.0+galaxy0` XML wrappers in a **Focaloop** tool panel section (`tools/focaloop/*.xml`), with optional support for unprivileged `GalaxyUserTool` YAML definitions (`enable_beta_tool_formats: true`). Note that the archived prototypes under `blueprints/` are legacy `0.1`–`0.3` references superseded by `tools/focaloop/*.xml`.

| File | Purpose |
|------|---------|
| `galaxy_25_focaloop.yml` | `galaxy.yml` template: Gravity on `127.0.0.1:8080`, closed registration, SQLite, `local_env` for Galaxy uploads, and `cached_explicit_singularity` Apptainer execution |
| `focaloop_tool_conf.xml` | Tool panel section registering all 8 `tools/focaloop/` XML wrappers (`expressionloop`, `variationloop`, `geneloop`, `assemblyloop`, `chrom_align`, `chromatinloop`, `metaloop`, `focaloop_query`) |
| `setup_galaxy25.sh` | Clones Galaxy `release_25.0`, preserves `id_secret` across re-runs, installs the prebuilt web client (`GALAXY_INSTALL_PREBUILT_CLIENT=1`), pulls `ghcr.io/nekrut/focaloop:0.5.0` into `$GALAXY_ROOT/images`, and probes HTTP `206` range access |

## Deployment Targets

| Environment | `GALAXY_ROOT` | Notes |
|-------------|---------------|-------|
| Dedicated workstation or VM | `/srv/galaxy-focaloop` | Default path for `data/`, `jobs/`, and cached `.sif` images |
| Shared HPC / user space | `$HOME/galaxy-focaloop` | Unprivileged install using the same script with custom `GALAXY_ROOT` |

## Setup Steps

1. Pull `ghcr.io/nekrut/focaloop:0.5.0` automatically during setup, or build the `.sif` locally from `container/Dockerfile` / `container/Apptainer.def` before running `setup_galaxy25.sh`:
   ```bash
   mkdir -p /srv/galaxy-focaloop/images
   docker build -f container/Dockerfile -t ghcr.io/nekrut/focaloop:0.5.0 .
   apptainer build /srv/galaxy-focaloop/images/focaloop_0.5.0.sif docker-daemon://ghcr.io/nekrut/focaloop:0.5.0
   ```
2. Run the installer (setting `GALAXY_ADMIN_EMAIL` to your administrator address, defaulting to `admin@example.org`):
   ```bash
   GALAXY_ROOT=/srv/galaxy-focaloop GALAXY_ADMIN_EMAIL=admin@example.org galaxy/setup_galaxy25.sh
   ```
   Re-running `galaxy/setup_galaxy25.sh` preserves the existing `id_secret` in `$GALAXY_ROOT/config/galaxy.yml` and installs Galaxy's prebuilt client assets via `GALAXY_INSTALL_PREBUILT_CLIENT=1`.
3. Start Galaxy via `galaxyctl`:
   ```bash
   GALAXY_CONFIG_FILE=/srv/galaxy-focaloop/config/galaxy.yml /srv/galaxy-focaloop/server/.venv/bin/galaxyctl start
   ```
   Gunicorn binds `127.0.0.1:8080` only. Expose it behind a TLS nginx reverse proxy or forward over SSH (`ssh -L 8080:127.0.0.1:8080 <host>`).
4. Registration is closed by default (`allow_user_creation: false`). Bootstrap the initial administrator account matching `GALAXY_ADMIN_EMAIL` by starting once with `GALAXY_CONFIG_OVERRIDE_ALLOW_USER_CREATION=true`, registering in the UI, and restarting without the override. Additional accounts are created under **Admin -> Users**.

## Architecture Notes

- **Uploads and internal tools run locally (`local_env`).** Galaxy's `__DATA_FETCH__`, `upload1`, `__SET_METADATA__`, `__EXPORT_HISTORY__`, and `__IMPORT_HISTORY__` tools run inside Galaxy's own Python `.venv` via `local_env` (`singularity_enabled: false`, `require_container: false`), so History file and collection uploads work without requiring a container mapping.
- **Cached Apptainer SIF resolution (`apptainer_local`).** All eight Focaloop tools run in `apptainer_local` (`require_container: true`, `conda_auto_install: false`). `cached_explicit_singularity` points `cache_directory` at `$GALAXY_ROOT/images`, and `setup_galaxy25.sh` links `$GALAXY_ROOT/images/docker:/ghcr.io/nekrut/focaloop:0.5.0` to the pre-pulled `focaloop_0.5.0.sif` so jobs start immediately without re-pulling from GHCR.
- **Outbound HTTP Range streaming.** Apptainer inherits host networking so Focaloop engines can stream Logan unitigs from AWS Open Data, SRA spot blocks via `xsra`, ENA HTTPS `206` byte ranges, and indexed remote CRAM slices.
- **Legacy UDT notes (`blueprints/`).** The prototypes in `blueprints/` are frozen legacy references rather than the primary `0.5.0` deployment surface. If you enable and register custom `GalaxyUserTool` definitions on Galaxy `25.0+`:
  1. Assign the submitting user a role of type `user_tool_execute` (`Role.types.USER_TOOL_EXECUTE`).
  2. Never use bash `$(cmd)` command substitution in `shell_command` because `cwl_utils` parses `$(...)` as CWL JavaScript expressions. Use `$PWD` or plain shell variables instead.
  3. Write bare image tags (`container: ghcr.io/nekrut/focaloop:0.5.0`) without a `docker://` prefix because `explicit_singularity` and `cached_explicit_singularity` prepend `docker://` automatically.
  4. If Total Perspective Vortex (`TPV`) is added later, explicitly add `accept: [tool_type_user_defined]` on the Apptainer destination because TPV rejects user-defined tools by default.
