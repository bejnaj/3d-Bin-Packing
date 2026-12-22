#!/usr/bin/env bash
# Compila e instala la app del visor para este usuario (~/.local). Repetir tras cambiar el código.
set -e
cd "$(dirname "$0")"
cargo build --release
install -Dm755 target/release/irbpp-visor ~/.local/bin/irbpp-visor
install -Dm644 irbpp-visor.svg ~/.local/share/icons/hicolor/scalable/apps/irbpp-visor.svg
mkdir -p ~/.local/share/applications
cat > ~/.local/share/applications/irbpp-visor.desktop <<F
[Desktop Entry]
Type=Application
Name=Visor IR-BPP
Comment=Cajas en vivo y avance de los experimentos
Exec=$HOME/.local/bin/irbpp-visor
Icon=irbpp-visor
Terminal=false
Categories=Science;
F
update-desktop-database ~/.local/share/applications 2>/dev/null || true
echo "Instalado: ~/.local/bin/irbpp-visor"
