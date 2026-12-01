"""Launch the frozen FreeSpeed policy; no RTC or PTS execution is introduced."""

from _bootstrap import PROJECT  # noqa: F401

from freespeed.model import main

if __name__ == "__main__":
    main()
