import requests
import sys
import time
from datetime import datetime

class AegisAPITester:
    def __init__(self, base_url="https://supply-chain-watch-1.preview.emergentagent.com"):
        self.base_url = base_url
        self.token = None
        self.tests_run = 0
        self.tests_passed = 0
        self.test_results = {}

    def run_test(self, name, method, endpoint, expected_status, data=None, headers=None):
        """Run a single API test"""
        url = f"{self.base_url}/{endpoint}"
        test_headers = {'Content-Type': 'application/json'}
        
        if headers:
            test_headers.update(headers)
        if self.token:
            test_headers['Authorization'] = f'Bearer {self.token}'

        self.tests_run += 1
        print(f"\n🔍 Testing {name}...")
        print(f"   URL: {url}")
        
        try:
            if method == 'GET':
                response = requests.get(url, headers=test_headers, timeout=15)
            elif method == 'POST':
                response = requests.post(url, json=data, headers=test_headers, timeout=15)
            elif method == 'DELETE':
                response = requests.delete(url, headers=test_headers, timeout=15)

            success = response.status_code == expected_status
            if success:
                self.tests_passed += 1
                print(f"✅ PASSED - Status: {response.status_code}")
                try:
                    response_data = response.json()
                    self.test_results[name] = {"status": "PASSED", "data": response_data}
                    return True, response_data
                except:
                    self.test_results[name] = {"status": "PASSED", "data": {}}
                    return True, {}
            else:
                print(f"❌ FAILED - Expected {expected_status}, got {response.status_code}")
                try:
                    error_data = response.json()
                    print(f"   Error: {error_data}")
                    self.test_results[name] = {"status": "FAILED", "error": f"Status {response.status_code}: {error_data}"}
                except:
                    self.test_results[name] = {"status": "FAILED", "error": f"Status {response.status_code}: {response.text[:200]}"}
                return False, {}

        except Exception as e:
            print(f"❌ FAILED - Error: {str(e)}")
            self.test_results[name] = {"status": "FAILED", "error": str(e)}
            return False, {}

    def test_auth_register(self, email, password, name="Test User"):
        """Test user registration"""
        success, response = self.run_test(
            "User Registration",
            "POST",
            "api/auth/register",
            200,
            data={"email": email, "password": password, "name": name}
        )
        if success and 'token' in response:
            self.token = response['token']
            print(f"   Token received: {self.token[:20]}...")
            return True
        return False

    def test_auth_login(self, email, password):
        """Test user login"""
        success, response = self.run_test(
            "User Login",
            "POST",
            "api/auth/login",
            200,
            data={"email": email, "password": password}
        )
        if success and 'token' in response:
            self.token = response['token']
            print(f"   Token received: {self.token[:20]}...")
            return True
        return False

    def test_auth_me(self):
        """Test get current user"""
        if not self.token:
            print("❌ No token available for auth/me test")
            return False
        
        success, response = self.run_test(
            "Get Current User",
            "GET",
            "api/auth/me",
            200
        )
        return success

    def test_countries(self):
        """Test get all countries"""
        success, response = self.run_test(
            "Get Countries",
            "GET",
            "api/countries",
            200
        )
        if success and isinstance(response, list):
            print(f"   Found {len(response)} countries")
            if len(response) >= 40:  # Check for exactly 40 countries as per requirement
                print("✅ Countries API returns required data (≥40 countries)")
            else:
                print(f"❌ Expected at least 40 countries, got {len(response)}")
        return success

    def test_trade_routes(self):
        """Test get trade routes"""
        success, response = self.run_test(
            "Get Trade Routes",
            "GET",
            "api/trade-routes",
            200
        )
        if success and isinstance(response, list):
            print(f"   Found {len(response)} trade routes")
            # Check categories distribution
            categories = {}
            for route in response:
                cat = route.get('category', 'unknown')
                categories[cat] = categories.get(cat, 0) + 1
            print(f"   Route categories: {categories}")
            if len(response) >= 90:
                print("✅ Trade routes API returns sufficient data (≥90 routes)")
            else:
                print(f"⚠️  Expected at least 90 routes, got {len(response)}")
        return success

    def test_bottlenecks(self):
        """Test get bottlenecks"""
        success, response = self.run_test(
            "Get Bottlenecks",
            "GET",
            "api/bottlenecks",
            200
        )
        if success and isinstance(response, list):
            print(f"   Found {len(response)} bottlenecks")
            if len(response) >= 6:  # Check for 6 bottlenecks as per requirement
                print("✅ Bottlenecks API returns sufficient data (≥6 bottlenecks)")
            else:
                print(f"⚠️  Expected at least 6 bottlenecks, got {len(response)}")
        return success

    def test_commodities(self):
        """Test get commodities"""
        success, response = self.run_test(
            "Get Commodities",
            "GET",
            "api/commodities",
            200
        )
        if success and isinstance(response, list):
            print(f"   Found {len(response)} commodity categories")
            # Check for specific required categories
            categories = [item['id'] for item in response if 'id' in item]
            required_categories = ['oil', 'pharma']
            for req_cat in required_categories:
                if req_cat in categories:
                    print(f"✅ Found required category: {req_cat}")
                else:
                    print(f"❌ Missing required category: {req_cat}")
        return success

    def test_simulate_strike_sa_oil(self):
        """Test strike simulation for Saudi Arabia with oil filter"""
        success, response = self.run_test(
            "Strike Simulation SA Oil",
            "POST",
            "api/simulate/strike",
            200,
            data={"country_code": "SA", "timeline": "1month", "commodity_filter": "oil"}
        )
        if success:
            if 'cascade_effects' in response:
                print(f"   SA Oil simulation shows {len(response['cascade_effects'])} cascade effects")
            if 'commodities_at_risk' in response:
                oil_commodities = [c for c in response['commodities_at_risk'] if c.get('category') == 'oil']
                print(f"   Found {len(oil_commodities)} oil-specific commodity impacts")
            if 'total_estimated_cost' in response:
                print(f"   Total estimated cost: ${response['total_estimated_cost']}B")
        return success

    def test_simulate_strike(self, country_code="CN"):
        """Test strike simulation"""
        success, response = self.run_test(
            "Strike Simulation CN",
            "POST",
            "api/simulate/strike",
            200,
            data={"country_code": country_code, "timeline": "1month"}
        )
        if success:
            if 'cascade_effects' in response:
                print(f"   CN simulation shows {len(response['cascade_effects'])} cascade effects")
                # Check for required categories in cascade effects
                categories_found = set()
                for effect in response['cascade_effects']:
                    if 'commodity' in effect:
                        # Extract category from commodity name
                        commodity = effect['commodity'].lower()
                        if 'oil' in commodity or 'petroleum' in commodity:
                            categories_found.add('oil')
                        elif 'semiconductor' in commodity or 'chip' in commodity or 'circuit' in commodity:
                            categories_found.add('semiconductors')
                        elif 'energy' in commodity or 'gas' in commodity or 'lng' in commodity:
                            categories_found.add('energy')
                print(f"   Categories found in cascade effects: {list(categories_found)}")
            if 'total_estimated_cost' in response:
                print(f"   Total estimated cost: ${response['total_estimated_cost']}B")
        return success

    def test_fx_rates(self):
        """Test FX rates"""
        success, response = self.run_test(
            "FX Rates",
            "GET",
            "api/fx/rates",
            200
        )
        if success and 'rates' in response:
            print(f"   Found rates for {len(response['rates'])} currencies")
        return success

    def test_news_ru(self):
        """Test news API for Russia specifically"""
        success, response = self.run_test(
            "Russia News with Sentiment",
            "GET",
            "api/news/RU",
            200
        )
        if success:
            if 'articles' in response:
                print(f"   Found {len(response['articles'])} news articles for Russia")
                # Check for sentiment analysis
                if response['articles']:
                    first_article = response['articles'][0]
                    if 'sentiment' in first_article and 'compound_score' in first_article:
                        print(f"✅ Sentiment analysis working: {first_article['sentiment']} ({first_article['compound_score']})")
                    else:
                        print("❌ Missing sentiment analysis in articles")
                if 'volatility_score' in response:
                    print(f"   Volatility score: {response['volatility_score']}")
                if 'warning_level' in response:
                    print(f"   Warning level: {response['warning_level']}")
        return success

    def test_news(self, country_code="US"):
        """Test news API - may return empty if API key is invalid"""
        success, response = self.run_test(
            "Country News",
            "GET",
            f"api/news/{country_code}",
            200
        )
        if success:
            if 'articles' in response:
                print(f"   Found {len(response['articles'])} news articles")
                if len(response['articles']) == 0:
                    print("   (News API may have invalid key - this is expected)")
        return success

    def test_watchlist_flow(self):
        """Test complete watchlist flow"""
        if not self.token:
            print("❌ No token available for watchlist tests")
            return False

        # Get watchlist
        success, watchlist = self.run_test(
            "Get Watchlist",
            "GET",
            "api/watchlist",
            200
        )
        if not success:
            return False

        # Add to watchlist
        success, new_item = self.run_test(
            "Add to Watchlist",
            "POST",
            "api/watchlist",
            200,
            data={
                "name": "Test Route",
                "route_from": "US",
                "route_to": "CN",
                "commodity": "Test Commodity"
            }
        )
        if not success:
            return False

        item_id = new_item.get('id')
        if not item_id:
            print("❌ No item ID returned from add watchlist")
            return False

        # Delete from watchlist
        success, _ = self.run_test(
            "Delete from Watchlist",
            "DELETE",
            f"api/watchlist/{item_id}",
            200
        )
        return success

    def print_summary(self):
        """Print test summary"""
        print(f"\n{'='*60}")
        print(f"📊 AEGIS GLOBE API TEST SUMMARY")
        print(f"{'='*60}")
        print(f"Tests Run: {self.tests_run}")
        print(f"Tests Passed: {self.tests_passed}")
        print(f"Tests Failed: {self.tests_run - self.tests_passed}")
        print(f"Success Rate: {(self.tests_passed/self.tests_run*100):.1f}%")
        
        # Print failed tests
        failed_tests = [name for name, result in self.test_results.items() if result["status"] == "FAILED"]
        if failed_tests:
            print(f"\n❌ FAILED TESTS:")
            for test_name in failed_tests:
                error = self.test_results[test_name]["error"]
                print(f"   • {test_name}: {error}")
        
        print(f"\n{'='*60}")
        return self.tests_passed == self.tests_run

def main():
    print("🚀 Starting AEGIS GLOBE API Testing...")
    print("=" * 60)
    
    tester = AegisAPITester()
    
    # Generate unique test user
    timestamp = int(time.time())
    test_email = f"test_user_{timestamp}@aegis.test"
    test_password = "TestPassword123!"
    
    # Test sequence based on review requirements
    print("\n🔐 TESTING AUTHENTICATION...")
    
    # Test registration
    if not tester.test_auth_register(test_email, test_password, "Test Analyst"):
        print("❌ Registration failed, trying to login with existing user...")
        if not tester.test_auth_login("test_user@aegis.test", "TestPassword123!"):
            print("❌ Both registration and login failed, continuing without auth...")
    
    # Test auth/me
    tester.test_auth_me()
    
    print("\n📊 TESTING CORE DATA ENDPOINTS...")
    
    # Test core endpoints
    tester.test_countries()
    tester.test_trade_routes()
    tester.test_bottlenecks()
    tester.test_commodities()
    
    print("\n⚡ TESTING SIMULATION & EXTERNAL APIs...")
    
    # Test simulation - CN comprehensive
    tester.test_simulate_strike("CN")  # China as specified in requirements
    
    # Test simulation - SA with oil filter
    tester.test_simulate_strike_sa_oil()
    
    # Test external APIs
    tester.test_fx_rates()
    tester.test_news("CN")
    
    # Test Russia news specifically for sentiment
    tester.test_news_ru()
    
    print("\n📋 TESTING WATCHLIST (Protected Routes)...")
    
    # Test watchlist flow
    tester.test_watchlist_flow()
    
    # Print summary and determine exit code
    success = tester.print_summary()
    return 0 if success else 1

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n❌ Test interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        sys.exit(1)