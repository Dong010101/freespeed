"""Isolated screening episode adapter; retain proven pairing/resume behavior."""
import libero_next_worker as base
from freespeed.libero_screen_episode import run_screen_episode

base.run_episode = run_screen_episode
if __name__ == '__main__':
    base.main()
