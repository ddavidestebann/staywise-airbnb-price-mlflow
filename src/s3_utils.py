"""Helpers to store and read the raw dataset in AWS S3 with boto3.

Credentials are resolved by boto3's standard chain: environment variables
(AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY), `~/.aws/credentials`
(created by `aws configure`), or an IAM role when running on AWS.
"""
import io
from pathlib import Path

import boto3
import pandas as pd
from botocore.exceptions import ClientError


def get_s3_client(region: str):
    return boto3.client("s3", region_name=region)


def ensure_bucket(client, bucket: str, region: str) -> None:
    """Create the bucket if it does not exist yet."""
    try:
        client.head_bucket(Bucket=bucket)
        print(f"Bucket s3://{bucket} already exists.")
    except ClientError as err:
        code = err.response["Error"]["Code"]
        if code not in ("404", "NoSuchBucket"):
            raise
        print(f"Creating bucket s3://{bucket} in {region} ...")
        if region == "us-east-1":
            client.create_bucket(Bucket=bucket)
        else:
            client.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )


def upload_file(local_path: Path, bucket: str, key: str, region: str,
                create_bucket: bool = False) -> str:
    client = get_s3_client(region)
    if create_bucket:
        ensure_bucket(client, bucket, region)
    client.upload_file(str(local_path), bucket, key)
    uri = f"s3://{bucket}/{key}"
    print(f"Uploaded {local_path.name} -> {uri}")
    return uri


def read_csv_from_s3(bucket: str, key: str, region: str) -> pd.DataFrame:
    """Download an object from S3 and parse it as CSV (no local copy)."""
    client = get_s3_client(region)
    obj = client.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))
