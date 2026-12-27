"""檢查目前環境的 Python 與套件版本是否符合 requirements.txt。用法：python check_env.py"""
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def main() -> int:
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    problems = 0
    if sys.version_info < (3, 12):
        print("[錯誤] 需要 Python 3.12 以上。")
        problems += 1
    requirements = Path(__file__).with_name("requirements.txt").read_text(encoding="utf-8")
    for line in requirements.split():
        name, wanted = line.split("==")
        try:
            installed = version(name)
        except PackageNotFoundError:
            print(f"[缺少] {name}（需要 {wanted}）")
            problems += 1
            continue
        if installed == wanted:
            print(f"[OK]   {name} {installed}")
        else:
            print(f"[不符] {name} {installed}（需要 {wanted}）")
            problems += 1
    print("環境檢查通過。" if problems == 0 else f"共有 {problems} 項問題。")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
