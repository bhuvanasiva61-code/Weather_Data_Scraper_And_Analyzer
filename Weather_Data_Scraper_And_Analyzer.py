# ============================================
# WEATHER DATA SCRAPER & ANALYSIS PIPELINE
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import requests
from bs4 import BeautifulSoup
import json
import time
from datetime import datetime, timedelta
import os
from fake_useragent import UserAgent
import sqlite3
from scipy import stats
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================
# 1. WEATHER DATA COLLECTION - MULTIPLE SOURCES
# ============================================

class WeatherDataCollector:
    """
    Unified weather data collector supporting multiple sources:
    - Open-Meteo API (free, no API key required)
    - OpenWeatherMap API (requires API key)
    - Web scraping (BeautifulSoup)
    """
    
    def __init__(self, openweather_key=None):
        self.openweather_key = openweather_key
        self.ua = UserAgent()
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': self.ua.random})
    
    # -------------------- Open-Meteo API (Free) --------------------
    def fetch_openmeteo_forecast(self, latitude, longitude, variables=None, forecast_days=7):
        """
        Fetch weather forecast from Open-Meteo API (free, no API key required)
        """
        if variables is None:
            variables = [
                "temperature_2m", "relative_humidity_2m", "precipitation",
                "wind_speed_10m", "wind_direction_10m", "pressure_msl",
                "cloudcover", "sunshine_duration", "uv_index"
            ]
        
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": variables,
            "forecast_days": forecast_days,
            "timezone": "auto"
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            # Convert to DataFrame
            df = pd.DataFrame(data['hourly'])
            df['time'] = pd.to_datetime(df['time'])
            
            print(f"✅ Open-Meteo: Retrieved {len(df)} hourly records")
            return df
            
        except Exception as e:
            print(f"❌ Open-Meteo API error: {e}")
            return None
    
    def fetch_openmeteo_historical(self, latitude, longitude, start_date, end_date, variables=None):
        """
        Fetch historical weather data from Open-Meteo API
        """
        if variables is None:
            variables = [
                "temperature_2m", "relative_humidity_2m", "precipitation",
                "wind_speed_10m", "pressure_msl"
            ]
        
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": variables,
            "timezone": "auto"
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            df = pd.DataFrame(data['hourly'])
            df['time'] = pd.to_datetime(df['time'])
            
            print(f"✅ Open-Meteo: Retrieved {len(df)} historical records")
            return df
            
        except Exception as e:
            print(f"❌ Open-Meteo historical API error: {e}")
            return None
    
    # -------------------- OpenWeatherMap API (Requires API Key) --------------------
    def fetch_openweather_current(self, city):
        """
        Fetch current weather from OpenWeatherMap API
        """
        if not self.openweather_key:
            print("⚠️ OpenWeatherMap API key required")
            return None
        
        url = "http://api.openweathermap.org/data/2.5/weather"
        params = {
            "q": city,
            "appid": self.openweather_key,
            "units": "metric"
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            weather_data = {
                'city': data['name'],
                'country': data['sys']['country'],
                'temperature': data['main']['temp'],
                'feels_like': data['main']['feels_like'],
                'temp_min': data['main']['temp_min'],
                'temp_max': data['main']['temp_max'],
                'humidity': data['main']['humidity'],
                'pressure': data['main']['pressure'],
                'weather_main': data['weather'][0]['main'],
                'weather_description': data['weather'][0]['description'],
                'wind_speed': data['wind'].get('speed', 0),
                'wind_deg': data['wind'].get('deg', 0),
                'clouds': data['clouds']['all'],
                'timestamp': datetime.now()
            }
            
            print(f"✅ OpenWeatherMap: Current weather for {city}")
            return weather_data
            
        except Exception as e:
            print(f"❌ OpenWeatherMap API error: {e}")
            return None
    
    def fetch_openweather_forecast(self, city, days=5):
        """
        Fetch 5-day weather forecast from OpenWeatherMap API
        """
        if not self.openweather_key:
            print("⚠️ OpenWeatherMap API key required")
            return None
        
        url = "http://api.openweathermap.org/data/2.5/forecast"
        params = {
            "q": city,
            "appid": self.openweather_key,
            "units": "metric"
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            forecast_data = []
            for item in data['list']:
                forecast_data.append({
                    'datetime': pd.to_datetime(item['dt_txt']),
                    'temperature': item['main']['temp'],
                    'feels_like': item['main']['feels_like'],
                    'humidity': item['main']['humidity'],
                    'pressure': item['main']['pressure'],
                    'weather_main': item['weather'][0]['main'],
                    'weather_description': item['weather'][0]['description'],
                    'wind_speed': item['wind']['speed'],
                    'wind_deg': item['wind'].get('deg', 0),
                    'clouds': item['clouds']['all'],
                    'precipitation': item.get('rain', {}).get('3h', 0)
                })
            
            df = pd.DataFrame(forecast_data)
            print(f"✅ OpenWeatherMap: Retrieved {len(df)} forecast records")
            return df
            
        except Exception as e:
            print(f"❌ OpenWeatherMap forecast error: {e}")
            return None
    
    # -------------------- Web Scraping (BeautifulSoup) --------------------
    def scrape_weather_com(self, region_path="hb.shtml"):
        """
        Scrape weather data from weather.com.cn using BeautifulSoup
        """
        base_url = "http://www.weather.com.cn/textFC/"
        url = f"{base_url}{region_path}"
        
        try:
            headers = {'User-Agent': self.ua.random}
            response = requests.get(url, headers=headers, timeout=30)
            response.encoding = 'utf-8'
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            table = soup.find('table', class_='twoInner')
            
            if not table:
                print("❌ Weather table not found")
                return None
            
            weather_data = []
            rows = table.find_all('tr')[1:]  # Skip header
            
            for row in rows:
                cols = row.find_all('td')
                if len(cols) >= 4:
                    weather_data.append({
                        'time': cols[0].get_text(strip=True),
                        'weather': cols[1].get_text(strip=True),
                        'temperature': cols[2].get_text(strip=True),
                        'wind': cols[3].get_text(strip=True),
                        'scrape_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    })
            
            df = pd.DataFrame(weather_data)
            print(f"✅ Web Scraper: Retrieved {len(df)} records from weather.com.cn")
            return df
            
        except Exception as e:
            print(f"❌ Web scraping error: {e}")
            return None
    
    def scrape_bbc_weather(self, location_id):
        """
        Scrape BBC Weather data (requires Playwright for JavaScript-rendered content)
        """
        try:
            from playwright.sync_api import sync_playwright
            
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                
                url = f"https://www.bbc.com/weather/{location_id}"
                page.goto(url, timeout=45000)
                
                # Wait for weather data to load
                page.wait_for_selector('[data-testid="weather-data"]', timeout=10000)
                
                # Extract data
                temperature = page.query_selector('[data-testid="temperature-value"]')
                weather_desc = page.query_selector('[data-testid="weather-description"]')
                
                data = {
                    'location_id': location_id,
                    'temperature': temperature.inner_text() if temperature else None,
                    'weather_description': weather_desc.inner_text() if weather_desc else None,
                    'scrape_time': datetime.now()
                }
                
                browser.close()
                print(f"✅ BBC Weather: Scraped data for location {location_id}")
                return data
                
        except ImportError:
            print("⚠️ Playwright not installed. Install with: pip install playwright")
            return None
        except Exception as e:
            print(f"❌ BBC Weather scraping error: {e}")
            return None

# ============================================
# 2. DATA STORAGE AND MANAGEMENT
# ============================================

class WeatherDataManager:
    """
    Manage weather data storage and retrieval
    """
    
    def __init__(self, db_path='weather_data.db'):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS weather_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location TEXT,
                latitude REAL,
                longitude REAL,
                timestamp DATETIME,
                temperature REAL,
                humidity INTEGER,
                pressure REAL,
                wind_speed REAL,
                wind_direction REAL,
                precipitation REAL,
                weather_description TEXT,
                source TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS weather_forecasts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location TEXT,
                latitude REAL,
                longitude REAL,
                forecast_time DATETIME,
                temperature REAL,
                humidity INTEGER,
                pressure REAL,
                wind_speed REAL,
                precipitation REAL,
                weather_description TEXT,
                source TEXT
            )
        ''')
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS weather_daily_summary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location TEXT,
                date DATE,
                avg_temperature REAL,
                max_temperature REAL,
                min_temperature REAL,
                total_precipitation REAL,
                avg_humidity INTEGER,
                avg_wind_speed REAL,
                dominant_weather TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        print("✅ Database initialized")
    
    def save_observations(self, df, location, latitude=None, longitude=None, source='api'):
        """Save weather observations to database"""
        if df is None or df.empty:
            return
        
        conn = sqlite3.connect(self.db_path)
        
        for _, row in df.iterrows():
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO weather_observations 
                (location, latitude, longitude, timestamp, temperature, humidity, 
                 pressure, wind_speed, wind_direction, precipitation, weather_description, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                location,
                latitude,
                longitude,
                row.get('time', datetime.now()),
                row.get('temperature_2m') or row.get('temperature'),
                row.get('relative_humidity_2m') or row.get('humidity'),
                row.get('pressure_msl') or row.get('pressure'),
                row.get('wind_speed_10m') or row.get('wind_speed'),
                row.get('wind_direction_10m') or row.get('wind_deg'),
                row.get('precipitation') or row.get('rain', 0),
                row.get('weather_description') or row.get('weather_main'),
                source
            ))
        
        conn.commit()
        conn.close()
        print(f"✅ Saved {len(df)} records to database")
    
    def load_observations(self, location=None, start_date=None, end_date=None):
        """Load weather observations from database"""
        conn = sqlite3.connect(self.db_path)
        
        query = "SELECT * FROM weather_observations WHERE 1=1"
        params = []
        
        if location:
            query += " AND location = ?"
            params.append(location)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        query += " ORDER BY timestamp"
        
        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        
        print(f"✅ Loaded {len(df)} records from database")
        return df
    
    def generate_daily_summary(self, location=None):
        """Generate daily summary statistics"""
        observations = self.load_observations(location)
        
        if observations.empty:
            print("❌ No observations found")
            return None
        
        observations['date'] = pd.to_datetime(observations['timestamp']).dt.date
        
        daily_summary = observations.groupby(['location', 'date']).agg({
            'temperature': ['mean', 'max', 'min'],
            'precipitation': 'sum',
            'humidity': 'mean',
            'wind_speed': 'mean',
            'weather_description': lambda x: x.mode()[0] if not x.empty else None
        })
        
        daily_summary.columns = [
            'avg_temperature', 'max_temperature', 'min_temperature',
            'total_precipitation', 'avg_humidity', 'avg_wind_speed', 'dominant_weather'
        ]
        daily_summary = daily_summary.reset_index()
        
        # Save to daily summary table
        conn = sqlite3.connect(self.db_path)
        for _, row in daily_summary.iterrows():
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO weather_daily_summary
                (location, date, avg_temperature, max_temperature, min_temperature,
                 total_precipitation, avg_humidity, avg_wind_speed, dominant_weather)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', tuple(row))
        conn.commit()
        conn.close()
        
        print(f"✅ Generated daily summary for {len(daily_summary)} days")
        return daily_summary

# ============================================
# 3. WEATHER DATA ANALYSIS
# ============================================

class WeatherAnalyzer:
    """
    Comprehensive weather data analysis
    """
    
    def __init__(self, df):
        self.df = df
        self.analyze_data()
    
    def analyze_data(self):
        """Perform comprehensive data analysis"""
        print("\n" + "="*60)
        print("🌤️ WEATHER DATA ANALYSIS")
        print("="*60)
        
        if self.df is None or self.df.empty:
            print("❌ No data available for analysis")
            return
        
        # Basic statistics
        print("\n📊 Basic Statistics:")
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            print(self.df[numeric_cols].describe())
        
        # Temperature analysis
        self.temperature_analysis()
        
        # Precipitation analysis
        self.precipitation_analysis()
        
        # Wind analysis
        self.wind_analysis()
        
        # Time series patterns
        self.time_series_analysis()
        
        # Anomaly detection
        self.detect_anomalies()
    
    def temperature_analysis(self):
        """Analyze temperature patterns"""
        print("\n🌡️ Temperature Analysis:")
        
        temp_cols = [col for col in self.df.columns if 'temp' in col.lower()]
        if not temp_cols:
            print("   No temperature data found")
            return
        
        temp_col = temp_cols[0]
        
        # Statistics
        print(f"   Mean Temperature: {self.df[temp_col].mean():.2f}°C")
        print(f"   Median Temperature: {self.df[temp_col].median():.2f}°C")
        print(f"   Temperature Range: {self.df[temp_col].min():.2f}°C - {self.df[temp_col].max():.2f}°C")
        print(f"   Temperature Std Dev: {self.df[temp_col].std():.2f}°C")
        
        # Skewness and kurtosis
        print(f"   Skewness: {self.df[temp_col].skew():.3f}")
        print(f"   Kurtosis: {self.df[temp_col].kurtosis():.3f}")
        
        # Identify extreme temperatures
        threshold_high = self.df[temp_col].mean() + 2 * self.df[temp_col].std()
        threshold_low = self.df[temp_col].mean() - 2 * self.df[temp_col].std()
        
        high_temp = self.df[self.df[temp_col] > threshold_high]
        low_temp = self.df[self.df[temp_col] < threshold_low]
        
        print(f"   Extreme High Temperatures (> {threshold_high:.1f}°C): {len(high_temp)} records")
        print(f"   Extreme Low Temperatures (< {threshold_low:.1f}°C): {len(low_temp)} records")
        
        # Temperature trend (if time column exists)
        if 'time' in self.df.columns or 'datetime' in self.df.columns:
            time_col = 'time' if 'time' in self.df.columns else 'datetime'
            self.df[time_col] = pd.to_datetime(self.df[time_col])
            sorted_df = self.df.sort_values(time_col)
            
            # Linear trend
            if len(sorted_df) > 1:
                x = np.arange(len(sorted_df))
                slope, intercept = np.polyfit(x, sorted_df[temp_col].values, 1)
                print(f"   Temperature Trend: {slope:.4f}°C per time step")
    
    def precipitation_analysis(self):
        """Analyze precipitation patterns"""
        print("\n☔ Precipitation Analysis:")
        
        precip_cols = [col for col in self.df.columns if 'precip' in col.lower() or 'rain' in col.lower()]
        if not precip_cols:
            print("   No precipitation data found")
            return
        
        precip_col = precip_cols[0]
        
        # Statistics
        total_precip = self.df[precip_col].sum()
        wet_days = len(self.df[self.df[precip_col] > 0])
        heavy_rain = len(self.df[self.df[precip_col] > 10])
        
        print(f"   Total Precipitation: {total_precip:.2f} mm")
        print(f"   Wet Days: {wet_days} ({wet_days/len(self.df)*100:.1f}%)")
        print(f"   Heavy Rain Days (>10mm): {heavy_rain}")
        print(f"   Max Daily Precipitation: {self.df[precip_col].max():.2f} mm")
        print(f"   Average Precipitation (wet days): {self.df[self.df[precip_col] > 0][precip_col].mean():.2f} mm")
    
    def wind_analysis(self):
        """Analyze wind patterns"""
        print("\n💨 Wind Analysis:")
        
        wind_cols = [col for col in self.df.columns if 'wind' in col.lower() and 'speed' in col.lower()]
        if not wind_cols:
            print("   No wind speed data found")
            return
        
        wind_col = wind_cols[0]
        
        # Statistics
        print(f"   Average Wind Speed: {self.df[wind_col].mean():.2f} m/s")
        print(f"   Max Wind Speed: {self.df[wind_col].max():.2f} m/s")
        print(f"   Wind Speed Range: {self.df[wind_col].min():.2f} - {self.df[wind_col].max():.2f} m/s")
        
        # Wind direction analysis (if available)
        wind_dir_cols = [col for col in self.df.columns if 'direction' in col.lower() and 'wind' in col.lower()]
        if wind_dir_cols:
            wind_dir = wind_dir_cols[0]
            # Calculate mean direction using circular statistics
            import cmath
            mean_dir = cmath.phase(sum(cmath.exp(1j * np.radians(d)) for d in self.df[wind_dir].dropna()) / len(self.df))
            mean_dir_deg = np.degrees(mean_dir) % 360
            print(f"   Mean Wind Direction: {mean_dir_deg:.1f}°")
    
    def time_series_analysis(self):
        """Analyze time series patterns"""
        print("\n📈 Time Series Analysis:")
        
        if 'time' not in self.df.columns and 'datetime' not in self.df.columns:
            print("   No time column found")
            return
        
        time_col = 'time' if 'time' in self.df.columns else 'datetime'
        self.df[time_col] = pd.to_datetime(self.df[time_col])
        
        # Extract time components
        self.df['hour'] = self.df[time_col].dt.hour
        self.df['day'] = self.df[time_col].dt.day
        self.df['month'] = self.df[time_col].dt.month
        self.df['dayofweek'] = self.df[time_col].dt.dayofweek
        
        # Diurnal patterns (if hourly data)
        if 'hour' in self.df.columns and 'temperature_2m' in self.df.columns:
            hourly_avg = self.df.groupby('hour')['temperature_2m'].mean()
            print(f"   Warmest hour: {hourly_avg.idxmax()}:00 ({hourly_avg.max():.2f}°C)")
            print(f"   Coldest hour: {hourly_avg.idxmin()}:00 ({hourly_avg.min():.2f}°C)")
            print(f"   Daily temperature range: {hourly_avg.max() - hourly_avg.min():.2f}°C")
        
        # Day of week patterns
        if 'dayofweek' in self.df.columns and 'temperature_2m' in self.df.columns:
            daily_avg = self.df.groupby('dayofweek')['temperature_2m'].mean()
            days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
            warmest_day = days[daily_avg.idxmax()]
            coldest_day = days[daily_avg.idxmin()]
            print(f"   Warmest day: {warmest_day} ({daily_avg.max():.2f}°C)")
            print(f"   Coldest day: {coldest_day} ({daily_avg.min():.2f}°C)")
        
        # Autocorrelation (if enough data)
        if len(self.df) > 24 and 'temperature_2m' in self.df.columns:
            series = self.df['temperature_2m'].dropna()
            if len(series) > 30:
                autocorr = [series.autocorr(lag) for lag in range(1, min(25, len(series)//2))]
                max_lag = np.argmax(autocorr[1:]) + 1  # Skip lag 0
                print(f"   Strongest autocorrelation at lag: {max_lag} hours")
    
    def detect_anomalies(self):
        """Detect weather anomalies"""
        print("\n🔍 Anomaly Detection:")
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        anomalies_found = False
        
        for col in numeric_cols:
            if 'time' in col.lower() or 'id' in col.lower() or 'hour' in col.lower() or 'month' in col.lower() or 'day' in col.lower():
                continue
            
            # Use IQR method
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            if IQR == 0:
                continue
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            
            if len(outliers) > 0:
                anomalies_found = True
                print(f"   {col}: {len(outliers)} anomalies ({len(outliers)/len(self.df)*100:.2f}%)")
        
        if not anomalies_found:
            print("   No significant anomalies detected")
    
    def visualize_weather(self):
        """Create comprehensive weather visualizations"""
        print("\n📊 Creating Weather Visualizations...")
        
        fig = plt.figure(figsize=(20, 16))
        
        # 1. Temperature time series
        temp_cols = [col for col in self.df.columns if 'temp' in col.lower()]
        time_col = 'time' if 'time' in self.df.columns else 'datetime' if 'datetime' in self.df.columns else None
        
        if temp_cols and time_col:
            plt.subplot(3, 3, 1)
            self.df[time_col] = pd.to_datetime(self.df[time_col])
            plt.plot(self.df[time_col], self.df[temp_cols[0]], color='red', alpha=0.7)
            plt.title('Temperature Time Series', fontsize=14, fontweight='bold')
            plt.xlabel('Time')
            plt.ylabel('Temperature (°C)')
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
        
        # 2. Temperature distribution
        if temp_cols:
            plt.subplot(3, 3, 2)
            self.df[temp_cols[0]].hist(bins=30, color='coral', edgecolor='black', alpha=0.7)
            plt.title('Temperature Distribution', fontsize=14, fontweight='bold')
            plt.xlabel('Temperature (°C)')
            plt.ylabel('Frequency')
        
        # 3. Humidity vs Temperature scatter
        hum_cols = [col for col in self.df.columns if 'humidity' in col.lower() or 'hum' in col.lower()]
        if temp_cols and hum_cols:
            plt.subplot(3, 3, 3)
            plt.scatter(self.df[temp_cols[0]], self.df[hum_cols[0]], alpha=0.5, color='blue')
            plt.title('Temperature vs Humidity', fontsize=14, fontweight='bold')
            plt.xlabel('Temperature (°C)')
            plt.ylabel('Humidity (%)')
            plt.grid(True, alpha=0.3)
        
        # 4. Wind speed distribution
        wind_cols = [col for col in self.df.columns if 'wind' in col.lower() and 'speed' in col.lower()]
        if wind_cols:
            plt.subplot(3, 3, 4)
            self.df[wind_cols[0]].hist(bins=20, color='green', edgecolor='black', alpha=0.7)
            plt.title('Wind Speed Distribution', fontsize=14, fontweight='bold')
            plt.xlabel('Wind Speed (m/s)')
            plt.ylabel('Frequency')
        
        # 5. Precipitation over time
        precip_cols = [col for col in self.df.columns if 'precip' in col.lower() or 'rain' in col.lower()]
        if precip_cols and time_col:
            plt.subplot(3, 3, 5)
            plt.bar(self.df[time_col], self.df[precip_cols[0]], color='blue', alpha=0.5)
            plt.title('Precipitation Over Time', fontsize=14, fontweight='bold')
            plt.xlabel('Time')
            plt.ylabel('Precipitation (mm)')
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
        
        # 6. Pressure trend
        pressure_cols = [col for col in self.df.columns if 'pressure' in col.lower() or 'msl' in col.lower()]
        if pressure_cols and time_col:
            plt.subplot(3, 3, 6)
            plt.plot(self.df[time_col], self.df[pressure_cols[0]], color='purple', alpha=0.7)
            plt.title('Atmospheric Pressure Trend', fontsize=14, fontweight='bold')
            plt.xlabel('Time')
            plt.ylabel('Pressure (hPa)')
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
        
        # 7. Hourly temperature pattern
        if 'hour' in self.df.columns and temp_cols:
            plt.subplot(3, 3, 7)
            hourly_temp = self.df.groupby('hour')[temp_cols[0]].mean()
            plt.plot(hourly_temp.index, hourly_temp.values, marker='o', color='orange', linewidth=2)
            plt.title('Average Temperature by Hour', fontsize=14, fontweight='bold')
            plt.xlabel('Hour')
            plt.ylabel('Temperature (°C)')
            plt.grid(True, alpha=0.3)
            plt.xticks(range(0, 24, 3))
        
        # 8. Monthly temperature pattern
        if 'month' in self.df.columns and temp_cols:
            plt.subplot(3, 3, 8)
            monthly_temp = self.df.groupby('month')[temp_cols[0]].mean()
            months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
            plt.bar(months, monthly_temp.values, color='crimson', alpha=0.7)
            plt.title('Average Temperature by Month', fontsize=14, fontweight='bold')
            plt.xlabel('Month')
            plt.ylabel('Temperature (°C)')
            plt.xticks(rotation=45)
        
        # 9. Weather conditions pie chart
        weather_cols = [col for col in self.df.columns if 'description' in col.lower() or 'main' in col.lower()]
        if weather_cols:
            plt.subplot(3, 3, 9)
            top_weather = self.df[weather_cols[0]].value_counts().head(6)
            plt.pie(top_weather.values, labels=top_weather.index, autopct='%1.1f%%')
            plt.title('Weather Conditions Distribution', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        # Interactive visualizations with Plotly
        self.interactive_visualizations()
    
    def interactive_visualizations(self):
        """Create interactive visualizations using Plotly"""
        
        if self.df.empty:
            return
        
        time_col = 'time' if 'time' in self.df.columns else 'datetime' if 'datetime' in self.df.columns else None
        if not time_col:
            return
        
        # Temperature time series
        temp_cols = [col for col in self.df.columns if 'temp' in col.lower()]
        if temp_cols:
            fig1 = px.line(self.df, x=time_col, y=temp_cols[0],
                          title='🌡️ Temperature Time Series',
                          labels={time_col: 'Time', temp_cols[0]: 'Temperature (°C)'})
            fig1.show()
        
        # Interactive scatter matrix
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns[:4]
        if len(numeric_cols) > 1:
            fig2 = px.scatter_matrix(self.df, dimensions=numeric_cols,
                                    title='📊 Weather Variables Correlation')
            fig2.show()
        
        # 3D temperature scatter
        if 'hour' in self.df.columns and 'month' in self.df.columns and temp_cols:
            fig3 = px.scatter_3d(self.df, x='hour', y='month', z=temp_cols[0],
                                color=temp_cols[0],
                                title='🌡️ Temperature by Hour and Month',
                                labels={'hour': 'Hour', 'month': 'Month', temp_cols[0]: 'Temperature (°C)'})
            fig3.show()

# ============================================
# 4. MAIN EXECUTION FUNCTION
# ============================================

def run_weather_pipeline(location="London", lat=51.5074, lon=-0.1278, api_key=None):
    """
    Main weather data collection and analysis pipeline
    """
    print("\n" + "="*60)
    print("🌤️ WEATHER DATA SCRAPER & ANALYSIS PIPELINE")
    print("="*60)
    
    # Initialize collector and manager
    collector = WeatherDataCollector(api_key)
    manager = WeatherDataManager()
    
    # 1. Collect data from multiple sources
    print("\n📡 Collecting Weather Data...")
    
    # Open-Meteo forecast
    forecast_df = collector.fetch_openmeteo_forecast(lat, lon, forecast_days=3)
    if forecast_df is not None:
        manager.save_observations(forecast_df, location, lat, lon, source='openmeteo')
    
    # Historical data (last 30 days)
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
    historical_df = collector.fetch_openmeteo_historical(lat, lon, start_date, end_date)
    if historical_df is not None:
        manager.save_observations(historical_df, location, lat, lon, source='openmeteo_historical')
    
    # OpenWeatherMap (if API key provided)
    if api_key:
        current = collector.fetch_openweather_current(location)
        if current:
            current_df = pd.DataFrame([current])
            manager.save_observations(current_df, location, lat, lon, source='openweather')
        
        forecast_owm = collector.fetch_openweather_forecast(location)
        if forecast_owm is not None:
            manager.save_observations(forecast_owm, location, lat, lon, source='openweather_forecast')
    
    # Web scraping
    scraped_df = collector.scrape_weather_com()
    if scraped_df is not None:
        # Save scraped data
        conn = sqlite3.connect('weather_data.db')
        scraped_df.to_sql('scraped_weather', conn, if_exists='replace', index=False)
        conn.close()
        print("✅ Saved scraped data to database")
    
    # 2. Load and analyze data
    print("\n📊 Loading Data for Analysis...")
    observations = manager.load_observations(location)
    
    if observations.empty:
        print("❌ No observations available for analysis")
        return
    
    # 3. Generate daily summary
    daily_summary = manager.generate_daily_summary(location)
    
    # 4. Analyze data
    analyzer = WeatherAnalyzer(observations)
    
    # 5. Visualize data
    analyzer.visualize_weather()
    
    # 6. Export results
    export_weather_results(observations, daily_summary, location)
    
    print("\n" + "="*60)
    print("✅ Weather Analysis Complete!")
    print("="*60)
    
    return observations, daily_summary

# ============================================
# 5. EXPORT RESULTS
# ============================================

def export_weather_results(observations, daily_summary, location):
    """
    Export weather analysis results to files
    """
    try:
        # Export to Excel
        with pd.ExcelWriter(f'weather_analysis_{location}.xlsx') as writer:
            observations.to_excel(writer, sheet_name='Observations', index=False)
            if daily_summary is not None:
                daily_summary.to_excel(writer, sheet_name='Daily_Summary', index=False)
        
        print(f"✅ Results exported to weather_analysis_{location}.xlsx")
        
        # Export to CSV
        observations.to_csv(f'weather_data_{location}.csv', index=False)
        print(f"✅ Data exported to weather_data_{location}.csv")
        
    except Exception as e:
        print(f"⚠️ Could not export results: {e}")

# ============================================
# 6. QUICK CONFIGURATION
# ============================================

class WeatherConfig:
    """Configuration for weather data collection"""
    
    # Pre-defined city coordinates
    CITIES = {
        'London': {'lat': 51.5074, 'lon': -0.1278},
        'New York': {'lat': 40.7128, 'lon': -74.0060},
        'Tokyo': {'lat': 35.6762, 'lon': 139.6503},
        'Paris': {'lat': 48.8566, 'lon': 2.3522},
        'Sydney': {'lat': -33.8688, 'lon': 151.2093},
        'Mumbai': {'lat': 19.0760, 'lon': 72.8777},
        'Singapore': {'lat': 1.3521, 'lon': 103.8198},
        'Dubai': {'lat': 25.2048, 'lon': 55.2708},
        'Moscow': {'lat': 55.7558, 'lon': 37.6173},
        'Cairo': {'lat': 30.0444, 'lon': 31.2357}
    }
    
    # Weather variables to collect
    DEFAULT_VARIABLES = [
        'temperature_2m', 'relative_humidity_2m', 'precipitation',
        'wind_speed_10m', 'wind_direction_10m', 'pressure_msl',
        'cloudcover', 'sunshine_duration', 'uv_index'
    ]

# ============================================
# 7. EXAMPLE USAGE
# ============================================

if __name__ == "__main__":
    # For OpenWeatherMap API (optional)
    YOUR_API_KEY = None  # Get from https://openweathermap.org/api
    
    # Run analysis for a city
    city = "London"
    coords = WeatherConfig.CITIES[city]
    
    observations, daily_summary = run_weather_pipeline(
        location=city,
        lat=coords['lat'],
        lon=coords['lon'],
        api_key=YOUR_API_KEY
    )