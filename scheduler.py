"""APScheduler wiring: runs the PDF report job once a day. Real, working
scheduling code -- like the daily-snapshot pattern in the vol-surface project,
this accumulates real history if left running, rather than faking a backlog.

Run with: python scheduler.py            (blocks, runs the job daily at 18:00 UTC)
          python scheduler.py --now       (runs the job once immediately, then exits)
"""
import argparse
import logging

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from report import generate_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def job():
    path = generate_report()
    logger.info(f"Daily risk report generated: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--now", action="store_true", help="run once immediately and exit")
    parser.add_argument("--hour", type=int, default=18, help="UTC hour to run daily (default 18:00, after US close)")
    args = parser.parse_args()

    if args.now:
        job()
    else:
        scheduler = BlockingScheduler()
        scheduler.add_job(job, CronTrigger(hour=args.hour, minute=0))
        logger.info(f"Scheduler started. Daily report job runs at {args.hour:02d}:00 UTC. Ctrl+C to stop.")
        scheduler.start()
