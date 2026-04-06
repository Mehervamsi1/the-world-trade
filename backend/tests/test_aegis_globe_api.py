"""
Aegis Globe API Tests
Tests for the Global Trade & Geopolitical Impact Simulator backend
"""
import pytest
import requests
import os

BASE_URL = os.environ.get('REACT_APP_BACKEND_URL', 'https://supply-chain-watch-1.preview.emergentagent.com')

class TestHealthAndRoot:
    """Basic API health checks"""
    
    def test_api_root(self):
        """Test API root endpoint returns version info"""
        response = requests.get(f"{BASE_URL}/api/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert data["message"] == "Aegis Globe API"
        assert "version" in data
        print(f"API Root: {data}")


class TestCountriesAPI:
    """Country data endpoint tests"""
    
    def test_get_all_countries(self):
        """Test getting all countries returns 40 countries"""
        response = requests.get(f"{BASE_URL}/api/countries")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 40
        print(f"Total countries: {len(data)}")
        
        # Verify country structure
        first_country = data[0]
        assert "code" in first_country
        assert "name" in first_country
        assert "gdp" in first_country
        assert "region" in first_country
        assert "exports" in first_country
        assert "imports" in first_country
        assert "trade_partners" in first_country
        assert "commodities" in first_country
    
    def test_get_country_us(self):
        """Test getting United States country data"""
        response = requests.get(f"{BASE_URL}/api/countries/US")
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == "US"
        assert data["name"] == "United States"
        assert data["gdp"] == 25460
        assert data["region"] == "North America"
        assert "exports" in data
        assert data["exports"]["total"] == 2085
        assert "imports" in data
        assert data["imports"]["total"] == 3277
        print(f"US Data: GDP={data['gdp']}B, Exports={data['exports']['total']}B, Imports={data['imports']['total']}B")
    
    def test_get_country_cn(self):
        """Test getting China country data"""
        response = requests.get(f"{BASE_URL}/api/countries/CN")
        assert response.status_code == 200
        data = response.json()
        assert data["code"] == "CN"
        assert data["name"] == "China"
        assert data["region"] == "East Asia"
        print(f"China Data: GDP={data['gdp']}B")
    
    def test_get_country_not_found(self):
        """Test getting non-existent country returns 404"""
        response = requests.get(f"{BASE_URL}/api/countries/XX")
        assert response.status_code == 404
        data = response.json()
        assert "detail" in data
        print(f"Not found response: {data}")


class TestTradeRoutesAPI:
    """Trade routes endpoint tests"""
    
    def test_get_all_trade_routes(self):
        """Test getting all trade routes returns 90 routes"""
        response = requests.get(f"{BASE_URL}/api/trade-routes")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 90
        print(f"Total trade routes: {len(data)}")
        
        # Verify route structure
        first_route = data[0]
        assert "from" in first_route
        assert "to" in first_route
        assert "type" in first_route
        assert "volume" in first_route
        assert "commodity" in first_route
        assert "category" in first_route
    
    def test_get_trade_routes_by_country(self):
        """Test filtering trade routes by country"""
        response = requests.get(f"{BASE_URL}/api/trade-routes?country=US")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0
        # All routes should involve US
        for route in data:
            assert route["from"] == "US" or route["to"] == "US"
        print(f"US trade routes: {len(data)}")
    
    def test_get_trade_routes_by_category_oil(self):
        """Test filtering trade routes by oil category"""
        response = requests.get(f"{BASE_URL}/api/trade-routes?category=oil")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0
        # All routes should be oil category
        for route in data:
            assert route["category"] == "oil"
        print(f"Oil trade routes: {len(data)}")
    
    def test_get_trade_routes_by_category_semiconductors(self):
        """Test filtering trade routes by semiconductors category"""
        response = requests.get(f"{BASE_URL}/api/trade-routes?category=semiconductors")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) > 0
        for route in data:
            assert route["category"] == "semiconductors"
        print(f"Semiconductor trade routes: {len(data)}")


class TestBottlenecksAPI:
    """Bottleneck data endpoint tests"""
    
    def test_get_bottlenecks(self):
        """Test getting all bottlenecks returns 6 chokepoints"""
        response = requests.get(f"{BASE_URL}/api/bottlenecks")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 6
        print(f"Total bottlenecks: {len(data)}")
        
        # Verify bottleneck structure
        first_bn = data[0]
        assert "id" in first_bn
        assert "name" in first_bn
        assert "lat" in first_bn
        assert "lng" in first_bn
        assert "daily_trade_value" in first_bn
        assert "risk_score" in first_bn
        
        # Check known bottlenecks exist
        bn_names = [bn["name"] for bn in data]
        assert "Suez Canal" in bn_names
        assert "Strait of Hormuz" in bn_names
        assert "Strait of Malacca" in bn_names
        assert "Panama Canal" in bn_names
        assert "Taiwan Strait" in bn_names
        print(f"Bottlenecks: {bn_names}")


class TestStrikeSimulationAPI:
    """Strike simulation endpoint tests"""
    
    def test_simulate_strike_us(self):
        """Test strike simulation on United States"""
        response = requests.post(
            f"{BASE_URL}/api/simulate/strike",
            json={"country_code": "US"}
        )
        assert response.status_code == 200
        data = response.json()
        
        # Verify response structure
        assert "target" in data
        assert data["target"]["code"] == "US"
        assert data["target"]["name"] == "United States"
        
        assert "timeline" in data
        assert data["timeline"] == "1month"
        
        assert "direct_impact" in data
        assert "export_loss_billion" in data["direct_impact"]
        assert "import_loss_billion" in data["direct_impact"]
        assert "total_trade_disruption" in data["direct_impact"]
        
        assert "cascade_effects" in data
        assert isinstance(data["cascade_effects"], list)
        assert len(data["cascade_effects"]) > 0
        
        assert "commodities_at_risk" in data
        assert "affected_routes" in data
        assert "affected_countries" in data
        assert "total_estimated_cost" in data
        
        print(f"US Strike Simulation: Total cost={data['total_estimated_cost']}B, Affected countries={data['affected_countries']}")
    
    def test_simulate_strike_cn_with_timeline(self):
        """Test strike simulation on China with 1 year timeline"""
        response = requests.post(
            f"{BASE_URL}/api/simulate/strike",
            json={"country_code": "CN", "timeline": "1year"}
        )
        assert response.status_code == 200
        data = response.json()
        
        assert data["target"]["code"] == "CN"
        assert data["timeline"] == "1year"
        assert data["total_estimated_cost"] > 0
        print(f"China Strike (1Y): Total cost={data['total_estimated_cost']}B")
    
    def test_simulate_strike_sa_with_oil_filter(self):
        """Test strike simulation on Saudi Arabia with oil commodity filter"""
        response = requests.post(
            f"{BASE_URL}/api/simulate/strike",
            json={"country_code": "SA", "commodity_filter": "oil"}
        )
        assert response.status_code == 200
        data = response.json()
        
        assert data["target"]["code"] == "SA"
        # All commodities at risk should be oil
        for commodity in data["commodities_at_risk"]:
            assert commodity["category"] == "oil"
        print(f"SA Oil Strike: Affected routes={data['affected_routes']}")
    
    def test_simulate_strike_invalid_country(self):
        """Test strike simulation on non-existent country returns 404"""
        response = requests.post(
            f"{BASE_URL}/api/simulate/strike",
            json={"country_code": "XX"}
        )
        assert response.status_code == 404


class TestNewsAPI:
    """News/sentiment endpoint tests"""
    
    def test_get_news_us(self):
        """Test getting news for United States"""
        response = requests.get(f"{BASE_URL}/api/news/US")
        assert response.status_code == 200
        data = response.json()
        
        assert data["country_code"] == "US"
        assert data["country_name"] == "United States"
        assert "articles" in data
        assert isinstance(data["articles"], list)
        assert "volatility_score" in data
        assert "negative_percentage" in data
        assert "warning_level" in data
        assert data["warning_level"] in ["low", "moderate", "high", "critical"]
        
        # Check article structure
        if len(data["articles"]) > 0:
            article = data["articles"][0]
            assert "title" in article
            assert "sentiment" in article
            assert article["sentiment"] in ["positive", "negative", "neutral"]
            assert "compound_score" in article
        
        print(f"US News: {len(data['articles'])} articles, volatility={data['volatility_score']}, warning={data['warning_level']}")
    
    def test_get_news_cn(self):
        """Test getting news for China"""
        response = requests.get(f"{BASE_URL}/api/news/CN")
        assert response.status_code == 200
        data = response.json()
        assert data["country_code"] == "CN"
        print(f"China News: {len(data['articles'])} articles")
    
    def test_get_news_invalid_country(self):
        """Test getting news for non-existent country returns 404"""
        response = requests.get(f"{BASE_URL}/api/news/XX")
        assert response.status_code == 404


class TestCommoditiesAPI:
    """Commodities endpoint tests"""
    
    def test_get_commodities(self):
        """Test getting all commodity categories"""
        response = requests.get(f"{BASE_URL}/api/commodities")
        assert response.status_code == 200
        data = response.json()
        
        assert isinstance(data, list)
        assert len(data) == 8  # 8 commodity categories
        
        # Check all expected categories exist
        category_ids = [c["id"] for c in data]
        expected = ["oil", "energy", "semiconductors", "grain", "metals", "vehicles", "pharma", "tech"]
        for exp in expected:
            assert exp in category_ids
        
        # Verify structure
        for commodity in data:
            assert "id" in commodity
            assert "name" in commodity
            assert "color" in commodity
            assert "items" in commodity
            assert isinstance(commodity["items"], list)
        
        print(f"Commodities: {category_ids}")


class TestFxRatesAPI:
    """FX rates endpoint tests"""
    
    def test_get_fx_rates(self):
        """Test getting FX rates"""
        response = requests.get(f"{BASE_URL}/api/fx/rates")
        assert response.status_code == 200
        data = response.json()
        
        assert "base" in data
        assert data["base"] == "USD"
        assert "rates" in data
        assert "timestamp" in data
        
        # Check some rates exist (may be fallback rates)
        rates = data["rates"]
        assert len(rates) > 0
        print(f"FX Rates: {list(rates.keys())}")


class TestCategoryRouteCount:
    """Verify route counts by category"""
    
    def test_all_category_route_counts(self):
        """Test that all categories have expected route counts"""
        response = requests.get(f"{BASE_URL}/api/trade-routes")
        assert response.status_code == 200
        routes = response.json()
        
        # Count routes by category
        category_counts = {}
        for route in routes:
            cat = route["category"]
            category_counts[cat] = category_counts.get(cat, 0) + 1
        
        print(f"Route counts by category: {category_counts}")
        
        # Verify all 8 categories have routes
        expected_categories = ["oil", "energy", "semiconductors", "grain", "metals", "vehicles", "pharma", "tech"]
        for cat in expected_categories:
            assert cat in category_counts, f"Missing category: {cat}"
            assert category_counts[cat] > 0, f"No routes for category: {cat}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
