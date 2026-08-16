#!/usr/bin/env python3
"""
GitHub + jsDelivr CDN Image Bed - Standalone Version
For use by DrawForge pipeline.
"""

import os
import sys
import base64
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime

import httpx

# Configuration
GITHUB_REPO = "Frank2T/image-bed"
GITHUB_BRANCH = "main"
GITHUB_API_BASE = "https://api.github.com"
JSDELIVR_BASE = f"https://cdn.jsdelivr.net/gh/{GITHUB_REPO}@{GITHUB_BRANCH}"


def get_github_token() -> str:
    """Get GitHub token from environment or gh CLI."""
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        return token

    try:
        result = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception as e:
        print(f"Error getting GitHub token: {e}", file=sys.stderr)
        print("Please set GITHUB_TOKEN or run: gh auth login", file=sys.stderr)
        sys.exit(1)


def generate_filename(original_filename: str, use_temp: bool = False) -> str:
    """Generate unique filename with timestamp and hash."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_hash = hashlib.md5(original_filename.encode()).hexdigest()[:8]
    ext = Path(original_filename).suffix or ".png"

    if use_temp:
        return f"temp/{timestamp}_{file_hash}{ext}"
    else:
        date_str = datetime.now().strftime("%Y/%m")
        return f"images/{date_str}/{timestamp}_{file_hash}{ext}"


def upload_to_github(content: bytes, github_path: str, filename: str, token: str) -> bool:
    """Upload file to GitHub repository."""
    content_base64 = base64.b64encode(content).decode("utf-8")

    url = f"{GITHUB_API_BASE}/repos/{GITHUB_REPO}/contents/{github_path}"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
    }

    data = {
        "message": f"Upload image: {filename}",
        "content": content_base64,
        "branch": GITHUB_BRANCH,
    }

    with httpx.Client(timeout=60.0) as client:
        # Check if file exists
        resp = client.get(url, headers=headers, params={"ref": GITHUB_BRANCH})
        if resp.status_code == 200:
            existing = resp.json()
            data["sha"] = existing["sha"]

        # Upload/Update file
        resp = client.put(url, headers=headers, json=data)

        if resp.status_code in [200, 201]:
            print(f"✓ Uploaded to GitHub: {github_path}", file=sys.stderr)
            return True
        else:
            print(f"✗ GitHub upload failed: {resp.status_code} - {resp.text[:200]}", file=sys.stderr)
            return False


def get_cdn_url(github_path: str) -> str:
    """Get jsDelivr CDN URL for the uploaded file."""
    return f"{JSDELIVR_BASE}/{github_path}"


def upload_image(file_path: str, use_temp: bool = True) -> dict:
    """
    Upload image file to GitHub + jsDelivr CDN.

    Args:
        file_path: Path to image file
        use_temp: Use temp folder for temporary uploads

    Returns:
        dict with keys: cdn_url, github_path, success, error
    """
    if not os.path.exists(file_path):
        return {"success": False, "error": f"File not found: {file_path}"}

    try:
        # Get GitHub token
        token = get_github_token()

        # Read file
        with open(file_path, "rb") as f:
            content = f.read()

        # Generate unique filename
        original_name = Path(file_path).name
        github_path = generate_filename(original_name, use_temp)

        # Upload to GitHub
        success = upload_to_github(content, github_path, original_name, token)

        if success:
            cdn_url = get_cdn_url(github_path)
            return {
                "success": True,
                "cdn_url": cdn_url,
                "github_path": github_path,
            }
        else:
            return {"success": False, "error": "GitHub upload failed"}

    except Exception as e:
        return {"success": False, "error": str(e)}


def upload_image_base64(image_base64: str, filename: str = "image.png", use_temp: bool = True) -> dict:
    """
    Upload base64-encoded image to GitHub + jsDelivr CDN.

    Returns:
        dict with keys: cdn_url, github_path, success, error
    """
    try:
        # Decode base64 to bytes
        image_bytes = base64.b64decode(image_base64)

        # Get GitHub token
        token = get_github_token()

        # Generate unique filename
        github_path = generate_filename(filename, use_temp)

        # Upload to GitHub
        success = upload_to_github(image_bytes, github_path, filename, token)

        if success:
            cdn_url = get_cdn_url(github_path)
            return {
                "success": True,
                "cdn_url": cdn_url,
                "github_path": github_path,
            }
        else:
            return {"success": False, "error": "GitHub upload failed"}

    except Exception as e:
        return {"success": False, "error": str(e)}


def delete_from_github(github_path: str, token: str) -> bool:
    """Delete file from GitHub repository."""
    url = f"{GITHUB_API_BASE}/repos/{GITHUB_REPO}/contents/{github_path}"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
    }

    # Get SHA first
    resp = httpx.get(url, headers=headers, params={"ref": GITHUB_BRANCH})
    if resp.status_code != 200:
        print(f"File not found: {github_path}", file=sys.stderr)
        return False

    sha = resp.json()["sha"]

    # Delete
    resp = httpx.delete(url, headers=headers, json={
        "message": f"Delete image: {github_path}",
        "sha": sha,
        "branch": GITHUB_BRANCH,
    })

    return resp.status_code == 200


if __name__ == "__main__":
    # CLI usage
    if len(sys.argv) < 3:
        print("Usage: python image_bed.py <upload|upload-base64> <file_or_base64> [--temp]")
        sys.exit(1)

    command = sys.argv[1]
    arg = sys.argv[2]
    use_temp = "--temp" in sys.argv

    if command == "upload":
        result = upload_image(arg, use_temp)
    elif command == "upload-base64":
        result = upload_image_base64(arg, use_temp=use_temp)
    else:
        print(f"Unknown command: {command}", file=sys.stderr)
        sys.exit(1)

    import json
    print(json.dumps(result, indent=2))
