"""Step 1 - Upload the raw Airbnb listings CSV to S3.

Usage:
    python src/upload_to_s3.py --create-bucket
    python src/upload_to_s3.py --bucket my-bucket --key airbnb/raw_data/listings.csv
"""
import argparse
from pathlib import Path

import config
from s3_utils import upload_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, default=config.LOCAL_RAW_PATH)
    parser.add_argument("--bucket", default=config.S3_BUCKET)
    parser.add_argument("--key", default=config.S3_RAW_KEY)
    parser.add_argument("--region", default=config.AWS_REGION)
    parser.add_argument("--create-bucket", action="store_true",
                        help="Create the bucket if it does not exist")
    args = parser.parse_args()

    if args.bucket == "your-bucket-name":
        parser.error("Set S3_BUCKET in .env or pass --bucket")
    if not args.file.exists():
        parser.error(f"File not found: {args.file}")

    upload_file(args.file, args.bucket, args.key, args.region, args.create_bucket)


if __name__ == "__main__":
    main()
