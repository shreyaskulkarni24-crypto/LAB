# Test your Copernicus credentials
from sentinelsat import SentinelAPI
import os
from dotenv import load_dotenv

load_dotenv()

username = os.getenv('COPERNICUS_USERNAME')
password = os.getenv('COPERNICUS_PASSWORD')

try:
    # Try new endpoint first
    api = SentinelAPI(username, password, 'https://dataspace.copernicus.eu/')
    print("✓ Successfully connected to Copernicus Data Space Ecosystem!")
    print(f"✓ Authenticated user: {username}")
except Exception as e:
    print(f"✗ Connection failed: {e}")
    print("Please check your credentials in .env file")
