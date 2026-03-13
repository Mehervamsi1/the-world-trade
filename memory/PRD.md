# Aegis Globe - PRD

## Original Problem Statement
Build "Aegis Globe" - a Global Trade & Geopolitical Impact Simulator. A 3D interactive globe application for high-frequency traders and geopolitical analysts that visualizes "hits" (war, sanctions, disasters) on countries, calculating direct and indirect economic costs across timelines.

## Architecture
- **Frontend**: React + Vanilla Three.js (3D globe), Framer Motion (animations), Tailwind CSS, Shadcn UI
- **Backend**: FastAPI + MongoDB + Python
- **APIs**: World News API (sentiment), Alpha Vantage (FX), with intelligent fallbacks
- **Auth**: JWT-based custom authentication

## User Personas
1. **High-frequency traders** - Need real-time supply chain risk assessment
2. **Geopolitical analysts** - Track cascade effects of conflicts on trade
3. **Supply chain risk managers** - Monitor bottleneck exposure
4. **Institutional investors** - Assess country-level economic risk

## Core Requirements
- 3D interactive globe with country markers and trade route arcs
- Strike/Hit simulation engine with cascade effects
- Commodity heatmap layers (Energy, Semiconductors, Grain, Metals)
- Side-pane analytics with glassmorphism
- News sentiment analysis with volatility scoring
- Multi-currency support with live FX rates
- Watchlist management (authenticated users)
- Bottleneck index for critical chokepoints

## What's Been Implemented (2026-03-13)
- [x] 3D interactive globe with 20 countries, 32 trade routes, 6 bottlenecks
- [x] Country markers with hover labels and click-to-select
- [x] Trade route arcs (Air: Cyan, Sea: Blue, Road: Amber)
- [x] Strike simulation engine with cascade + second-order effects
- [x] Side panel with Trade/Commodities/News tabs
- [x] Top bar with commodity filters, timeline selector, currency dropdown
- [x] JWT authentication (register/login)
- [x] Watchlist CRUD for trade routes
- [x] News sentiment analysis with VADER + fallback data
- [x] Alpha Vantage FX integration with caching
- [x] Bottleneck markers (Suez, Hormuz, Malacca, Panama, Taiwan Strait, Bosporus)
- [x] News ticker at bottom with sentiment-colored items
- [x] Neon-Noir dark theme with glassmorphism panels

## Prioritized Backlog
### P0 (Critical)
- None remaining for MVP

### P1 (Important)
- Real country border polygons (GeoJSON) instead of point markers
- Live trade data from UN Comtrade API
- Animated "marching ants" on trade route arcs
- User preferences persistence (default currency, commodity layer)

### P2 (Nice to have)
- Country-to-country comparison view
- Historical simulation playback
- Export simulation results as PDF/CSV
- WebSocket for real-time news updates
- Mobile-responsive layout
- Advanced sentiment analysis with LLM

## Next Tasks
1. Add GeoJSON country boundaries for richer globe visualization
2. Implement real-time trade data from UN Comtrade
3. Add marching ants animation on active trade routes
4. Add watchlist alerts/notifications system
5. Implement dashboard for saved simulation history
