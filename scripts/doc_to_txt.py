import os
import sys
import glob

import win32com.client

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
OUT_DIR = os.path.join(BASE_DIR, "data", "interim")

wdFormatText = 2          # plain text
wdFormatUnicodeText = 7   # not used; we read Range text directly


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    docs = sorted(glob.glob(os.path.join(RAW_DIR, "*.doc")))
    if not docs:
        print("No .doc files found in", RAW_DIR)
        return

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = False
    # msoAutomationSecurityForceDisable = 3 -> open without macros/prompts
    try:
        word.AutomationSecurity = 3
    except Exception:
        pass
    try:
        word.Options.ConfirmConversions = False
    except Exception:
        pass
    try:
        for path in docs:
            abspath = os.path.abspath(path)
            base = os.path.splitext(os.path.basename(path))[0]
            out = os.path.join(OUT_DIR, base + ".txt")
            if os.path.exists(out):
                print("skip (done):", base, flush=True)
                continue
            print("->", base, flush=True)
            # ConfirmConversions=False + OpenAndRepair avoid the modal prompts
            # that hang headless Word on some legacy .doc files.
            doc = word.Documents.Open(
                abspath,
                ConfirmConversions=False,
                ReadOnly=True,
                AddToRecentFiles=False,
                OpenAndRepair=True,
            )
            try:
                text = doc.Content.Text
            finally:
                doc.Close(False)
            with open(out, "w", encoding="utf-8") as f:
                f.write(text)
            print("   ok:", len(text), "chars", flush=True)
    finally:
        word.Quit()
    print("Done. Wrote", len(docs), "files to", OUT_DIR)


if __name__ == "__main__":
    main()
