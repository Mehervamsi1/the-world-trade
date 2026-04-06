# Aegis Globe - PRD

## Original Problem Statement
Build "Aegis Globe" - a Global Trade & Geopolitical Impact Simulator. 3D interactive globe for high-frequency traders and geopolitical analysts visualizing trade disruption cascade effects.

## Architecture
- **Frontend**: React + Vanilla Three.js (3D globe), Framer Motion, Tailwind CSS, Shadcn UI
- **Backend**: FastAPI + MongoDB
- **APIs**: World News API (sentiment w/ fallback), Alpha Vantage (FX), VADER Sentiment
- **Auth**: JWT-based custom authentication

## What's Been Implemented (2026-04-06)
- [x] 3D globe with **40 countries**, **90 trade routes**, **8 commodity categories**
- [x] Continent coastlines (North/South America, Europe, Africa, Asia, Australia + islands)
- [x] Country markers with always-visible labels, glow effects, invisible hitboxes
- [x] Trade route arcs colored by category (Oil: orange, Gas: red, Chips: cyan, etc.)
- [x] Strike simulation engine with cascade + second-order + bottleneck effects
- [x] Side panel (glassmorphism) with Trade/Commodities/News tabs
- [x] 8 commodity categories: Oil, Gas/LNG, Semiconductors, Grain, Metals, Vehicles, Pharma, Tech
- [x] Country search with Ctrl+K keyboard shortcut
- [x] JWT auth (register/login) with user menu
- [x] Watchlist CRUD for trade routes
- [x] News sentiment analysis with VADER + fallback mock data
- [x] Alpha Vantage FX integration with caching
- [x] 6 bottleneck markers (Suez, Hormuz, Malacca, Panama, Taiwan Strait, Bosporus)
- [x] LIVE INTEL news ticker with sentiment coloring
- [x] Dynamic route legend (category-specific when filtered)
- [x] Multi-timeline support (1W/1M/1Y)
- [x] Multi-currency conversion

## Prioritized Backlog
### P1
- Real GeoJSON country boundaries (filled polygons instead of point markers)
- Live trade data from UN Comtrade API
- Animated marching ants on trade arcs
- WebSocket for real-time news updates

### P2
- Country comparison mode
- Simulation history & replay
- Export reports (PDF/CSV)
- Mobile responsive layout
- Advanced LLM-powered sentiment analysis
- Portfolio risk mode
