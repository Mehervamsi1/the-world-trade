# Aegis Globe - Global Trade & Geopolitical Impact Simulator

## Original Problem Statement
Architect a high-end, real-time "Global Trade & Geopolitical Impact Simulator" named Aegis Globe. 3D interactive globe with "Neon-Noir" dark theme visualizing ripple effects of "hits" (war, sanctions) on countries, calculating direct/indirect economic costs. Features weighted dependency graph for supply chain contagion, commodity heatmaps, and real-time sentiment analysis via news API.

## Tech Stack
- Frontend: React, Three.js, three-globe, Tailwind CSS, Framer Motion, Shadcn UI
- Backend: FastAPI, MongoDB (via pymongo), VADER Sentiment Analysis
- 3D: three-globe for country polygon rendering, THREE.Raycaster for click detection

## What's Implemented
- Full FastAPI backend with trade/strike simulation, cascade logic, news sentiment, FX rates, bottlenecks
- 40 nations, 90 trade routes across 9 commodity categories (All, Oil, Gas/LNG, Chips, Grain, Metals, Pharma, Vehicles, Tech)
- 3D Globe with precise country borders using three-globe + TopoJSON (world-atlas@2)
- Unique colors for every country on the globe
- Manual raycasting for country click/hover detection (opens SidePanel)
- Strike mode simulation with cascade effects
- Ctrl+K country search overlay
- News ticker with sentiment analysis
- TopBar with commodity toggles, timeline selector, currency switcher
- Auth/Login/Watchlist fully removed per user request

## Key API Endpoints
- GET /api/countries - Fetch all 40 countries
- GET /api/countries/{code} - Fetch single country details
- GET /api/trade-routes - Fetch 90 trade routes (filterable by category/country)
- POST /api/simulate/strike - Run strike simulation with cascade effects
- GET /api/news/{code} - Fetch news with sentiment analysis
- GET /api/bottlenecks - Fetch 6 strategic chokepoints
- GET /api/fx/rates - Fetch FX rates
- GET /api/commodities - Fetch 8 commodity categories

## Architecture
```
/app/
  backend/
    server.py (FastAPI + all endpoints + in-memory data)
  frontend/src/
    App.js (Main layout, state management)
    components/
      Globe3D.js (three-globe, raycasting)
      TopBar.js (Commodity toggles, strike mode, search)
      SidePanel.js (Country analytics)
      SimulationPanel.js (Strike simulation results)
      NewsTicker.js (Live sentiment news)
      CountrySearch.js (Ctrl+K overlay)
    lib/api.js (API client)
    data/countries.js, coastlines.js
```

## Upcoming Tasks (P1)
- Ensure trade arc rendering on top of polygon layer remains stable
- Implement "Bottleneck Index" (Suez Canal / Strait of Hormuz) cascade logic for "Bullseye" effect

## Future Tasks (P2)
- Aviationstack (Flight) + OpenSeaMap (Maritime) real-time logistics mapping
