"""
Steam AI - Pazar Tahmin Uygulamasi
Bu dosyaya CIFT TIKLA (veya BASLAT.vbs kullan).
"""
import os
import sys
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)

REQUIRED_IMPORTS = [
    "streamlit", "xgboost", "sklearn", "pandas",
    "plotly", "groq", "joblib", "numpy",
]


def windows_unblock_folder():
    """Internetten inen ZIP'lerde Windows engelini otomatik kaldir."""
    if sys.platform != "win32":
        return
    try:
        ps = (
            f'Get-ChildItem -LiteralPath "{HERE}" -Recurse -ErrorAction SilentlyContinue '
            f'| Unblock-File -ErrorAction SilentlyContinue'
        )
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
            capture_output=True,
            timeout=120,
        )
    except Exception:
        pass


def header():
    print("=" * 64)
    print("  Steam AI: Pazar Tahmin Mekanizmasi")
    print("=" * 64)
    print()


def ensure_packages():
    missing = []
    for pkg in REQUIRED_IMPORTS:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if not missing:
        print("[1/3] Kutuphaneler kurulu, atlaniyor.\n")
        return

    print("[1/3] Eksik kutuphaneler:", ", ".join(missing))
    print("      Kurulum basliyor (ilk seferde 3-10 dakika, bekleyin).\n")

    subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]
    )
    print("\n      Kurulum tamamlandi.\n")


def ensure_model():
    if os.path.exists("steam_model.pkl"):
        print("[2/3] Model hazir, atlaniyor.\n")
        return
    print("[2/3] Model egitiliyor (bir kez)...")
    subprocess.check_call([sys.executable, "save_model.py"])
    print()


def run_app():
    print("[3/3] Uygulama aciliyor...")
    print("=" * 64)
    print("  Tarayici: http://localhost:8501")
    print("  Kapatmak: bu pencereyi kapat veya CTRL+C")
    print("=" * 64)
    print()
    subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py"])


def main():
    windows_unblock_folder()
    header()
    try:
        ensure_packages()
        ensure_model()
        run_app()
    except subprocess.CalledProcessError as exc:
        print(f"\n[HATA] Islem basarisiz (kod {exc.returncode}).")
        print("Internet ve Python kurulumunu kontrol edin.")
        input("\nCikmak icin Enter...")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nKapatildi.")
    except Exception as exc:
        print(f"\n[HATA] {exc}")
        input("\nCikmak icin Enter...")
        sys.exit(1)


if __name__ == "__main__":
    main()
