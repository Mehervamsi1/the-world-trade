import React, { useState, useEffect, useCallback } from "react";
import "@/App.css";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { Toaster } from "sonner";
import Globe3D from "@/components/Globe3D";
import TopBar from "@/components/TopBar";
import SidePanel from "@/components/SidePanel";
import SimulationPanel from "@/components/SimulationPanel";
import AuthModal from "@/components/AuthModal";
import NewsTicker from "@/components/NewsTicker";
import WatchlistPanel from "@/components/WatchlistPanel";
import { api } from "@/lib/api";

function Dashboard() {
  // State
  const [user, setUser] = useState(null);
  const [countries, setCountries] = useState([]);
  const [tradeRoutes, setTradeRoutes] = useState([]);
  const [bottlenecks, setBottlenecks] = useState([]);
  const [selectedCountry, setSelectedCountry] = useState(null);
  const [selectedCountryData, setSelectedCountryData] = useState(null);
  const [isStrikeMode, setIsStrikeMode] = useState(false);
  const [struckCountry, setStruckCountry] = useState(null);
  const [simulation, setSimulation] = useState(null);
  const [showSimPanel, setShowSimPanel] = useState(false);
  const [showSidePanel, setShowSidePanel] = useState(false);
  const [showAuthModal, setShowAuthModal] = useState(false);
  const [showWatchlist, setShowWatchlist] = useState(false);
  const [timeline, setTimeline] = useState("1month");
  const [commodityFilter, setCommodityFilter] = useState("all");
  const [currency, setCurrency] = useState("USD");
  const [fxRates, setFxRates] = useState({});
  const [countryVolatility, setCountryVolatility] = useState({});
  const [affectedCountries, setAffectedCountries] = useState([]);

  // Load initial data
  useEffect(() => {
    loadData();
    checkAuth();
  }, []);

  const loadData = async () => {
    try {
      const [countriesRes, routesRes, bottlenecksRes] = await Promise.all([
        api.getCountries(),
        api.getTradeRoutes(),
        api.getBottlenecks(),
      ]);
      setCountries(countriesRes.data);
      setTradeRoutes(routesRes.data);
      setBottlenecks(bottlenecksRes.data);
    } catch (e) {
      console.error("Failed to load data:", e);
    }
  };

  const checkAuth = async () => {
    const token = localStorage.getItem("aegis_token");
    if (token) {
      try {
        const res = await api.getMe();
        setUser(res.data);
      } catch {
        localStorage.removeItem("aegis_token");
      }
    }
  };

  // Load FX rates
  useEffect(() => {
    if (currency !== "USD") {
      api.getFxRates("USD", currency).then(res => {
        if (res.data?.rates?.[currency]) {
          setFxRates(res.data.rates);
        }
      }).catch(() => {});
    }
  }, [currency]);

  // Country click handler
  const handleCountryClick = useCallback(async (code) => {
    if (isStrikeMode) {
      // Run strike simulation
      setStruckCountry(code);
      try {
        const res = await api.simulateStrike({
          country_code: code,
          timeline,
          commodity_filter: commodityFilter !== "all" ? commodityFilter : null,
        });
        setSimulation(res.data);
        setShowSimPanel(true);
        setAffectedCountries(res.data.cascade_effects.map(e => e.country_code));
      } catch (e) {
        console.error("Simulation error:", e);
      }
    } else {
      // Show country details
      setSelectedCountry(code);
      try {
        const res = await api.getCountry(code);
        setSelectedCountryData(res.data);
        setShowSidePanel(true);
        setShowWatchlist(false);
      } catch (e) {
        console.error("Country fetch error:", e);
      }
    }
  }, [isStrikeMode, timeline, commodityFilter]);

  const handleLogout = () => {
    localStorage.removeItem("aegis_token");
    setUser(null);
  };

  const handleToggleStrike = () => {
    setIsStrikeMode(!isStrikeMode);
    if (isStrikeMode) {
      setStruckCountry(null);
      setSimulation(null);
      setShowSimPanel(false);
      setAffectedCountries([]);
    }
    document.body.style.cursor = !isStrikeMode ? "crosshair" : "default";
  };

  const handleWatchlistClick = () => {
    setShowWatchlist(!showWatchlist);
    setShowSidePanel(false);
  };

  const currentFxRate = fxRates[currency]?.rate || null;

  return (
    <div className="h-screen w-screen overflow-hidden bg-[#0a0a0a]" data-testid="aegis-dashboard">
      {/* 3D Globe */}
      <Globe3D
        tradeRoutes={tradeRoutes}
        selectedCountry={selectedCountry}
        struckCountry={struckCountry}
        isStrikeMode={isStrikeMode}
        commodityFilter={commodityFilter}
        bottlenecks={bottlenecks}
        countryVolatility={countryVolatility}
        onCountryClick={handleCountryClick}
        affectedCountries={affectedCountries}
      />

      {/* Top Bar */}
      <TopBar
        isStrikeMode={isStrikeMode}
        onToggleStrike={handleToggleStrike}
        timeline={timeline}
        onTimelineChange={setTimeline}
        commodityFilter={commodityFilter}
        onCommodityChange={setCommodityFilter}
        currency={currency}
        onCurrencyChange={setCurrency}
        user={user}
        onAuthClick={() => setShowAuthModal(true)}
        onLogout={handleLogout}
        onWatchlistClick={handleWatchlistClick}
      />

      {/* Country Side Panel */}
      <SidePanel
        country={selectedCountryData}
        isOpen={showSidePanel}
        onClose={() => { setShowSidePanel(false); setSelectedCountry(null); }}
        currency={currency}
        fxRate={currentFxRate}
        user={user}
        tradeRoutes={tradeRoutes}
        timeline={timeline}
      />

      {/* Simulation Panel */}
      <SimulationPanel
        simulation={simulation}
        isOpen={showSimPanel}
        onClose={() => { setShowSimPanel(false); setStruckCountry(null); setAffectedCountries([]); }}
        currency={currency}
        fxRate={currentFxRate}
      />

      {/* Auth Modal */}
      <AuthModal
        isOpen={showAuthModal}
        onClose={() => setShowAuthModal(false)}
        onLogin={setUser}
      />

      {/* Watchlist Panel */}
      <WatchlistPanel
        isOpen={showWatchlist}
        onClose={() => setShowWatchlist(false)}
        user={user}
      />

      {/* News Ticker */}
      <NewsTicker />

      {/* Status indicator */}
      <div className="fixed bottom-10 left-4 z-30 flex items-center gap-2" data-testid="status-indicator">
        <div className="w-1.5 h-1.5 rounded-full bg-green-400 animate-pulse" />
        <span className="text-[10px] text-gray-500 font-mono uppercase tracking-wider">
          {isStrikeMode ? "STRIKE MODE ACTIVE" : `${countries.length} NATIONS | ${tradeRoutes.length} ROUTES`}
        </span>
      </div>

      {/* Legend */}
      <div className="fixed bottom-10 right-4 z-30 flex items-center gap-4" data-testid="route-legend">
        <div className="flex items-center gap-1.5">
          <div className="w-4 h-0.5 bg-[#00f3ff]" />
          <span className="text-[10px] text-gray-500 font-mono">AIR</span>
        </div>
        <div className="flex items-center gap-1.5">
          <div className="w-4 h-0.5 bg-[#007aff]" />
          <span className="text-[10px] text-gray-500 font-mono">SEA</span>
        </div>
        <div className="flex items-center gap-1.5">
          <div className="w-4 h-0.5 bg-[#ffcc00]" />
          <span className="text-[10px] text-gray-500 font-mono">ROAD</span>
        </div>
      </div>

      <Toaster
        position="bottom-right"
        toastOptions={{
          style: {
            background: "rgba(0,0,0,0.9)",
            border: "1px solid rgba(255,255,255,0.1)",
            color: "#ffffff",
            fontFamily: "JetBrains Mono",
            fontSize: "12px",
          },
        }}
      />
    </div>
  );
}

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Dashboard />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
