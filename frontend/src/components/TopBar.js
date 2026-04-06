import React from "react";
import { motion } from "framer-motion";
import { Crosshair, Shield, Layers, Clock, DollarSign, Bookmark, LogIn, LogOut, User, ChevronDown, Zap, Droplets, Cpu, Wheat, Fuel, Pill, Car, CircuitBoard, Mountain, Shirt, Search } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger, DropdownMenuSeparator, DropdownMenuLabel } from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipTrigger, TooltipProvider } from "@/components/ui/tooltip";

const TIMELINES = [
  { value: "1week", label: "1W" },
  { value: "1month", label: "1M" },
  { value: "1year", label: "1Y" },
];

const COMMODITY_LAYERS = [
  { value: "all", label: "All", icon: Layers, color: "text-white" },
  { value: "oil", label: "Oil", icon: Fuel, color: "text-orange-400" },
  { value: "energy", label: "Gas/LNG", icon: Zap, color: "text-red-400" },
  { value: "semiconductors", label: "Chips", icon: Cpu, color: "text-cyan-400" },
  { value: "grain", label: "Grain", icon: Wheat, color: "text-yellow-400" },
  { value: "metals", label: "Metals", icon: Mountain, color: "text-blue-400" },
  { value: "pharma", label: "Pharma", icon: Pill, color: "text-emerald-400" },
  { value: "vehicles", label: "Vehicles", icon: Car, color: "text-purple-400" },
  { value: "tech", label: "Tech", icon: CircuitBoard, color: "text-pink-400" },
];

const CURRENCIES = ["USD", "EUR", "GBP", "JPY", "CNY", "INR", "KRW", "BRL", "AUD", "CAD"];

export default function TopBar({
  isStrikeMode,
  onToggleStrike,
  timeline,
  onTimelineChange,
  commodityFilter,
  onCommodityChange,
  currency,
  onCurrencyChange,
  user,
  onAuthClick,
  onLogout,
  onWatchlistClick,
  onSearchClick,
}) {
  return (
    <TooltipProvider delayDuration={200}>
      <motion.div
        initial={{ y: -60, opacity: 0 }}
        animate={{ y: 0, opacity: 1 }}
        transition={{ duration: 0.5, ease: "easeOut" }}
        className="fixed top-0 left-0 right-0 z-50 glass-panel"
        data-testid="top-bar"
      >
        <div className="flex items-center justify-between px-4 py-2">
          {/* Left: Logo + Strike */}
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2">
              <Shield className="w-5 h-5 text-[#00f3ff]" />
              <span className="text-lg font-bold tracking-wider uppercase" style={{ fontFamily: "Rajdhani" }}>
                <span className="text-[#00f3ff] neon-text-cyan">AEGIS</span>{" "}
                <span className="text-white">GLOBE</span>
              </span>
            </div>

            <div className="w-px h-6 bg-white/10" />

            {/* Strike Mode Toggle */}
            <Tooltip>
              <TooltipTrigger asChild>
                <button
                  data-testid="strike-mode-btn"
                  onClick={onToggleStrike}
                  className={`flex items-center gap-2 px-4 py-1.5 text-xs font-bold uppercase tracking-wider transition-all ${
                    isStrikeMode
                      ? "bg-red-500/20 border border-red-500 text-red-400 neon-glow-red strike-active"
                      : "border border-white/20 text-gray-400 hover:border-white/40 hover:text-white"
                  }`}
                  style={{ fontFamily: "Rajdhani" }}
                >
                  <Crosshair className="w-4 h-4" />
                  {isStrikeMode ? "STRIKE ON" : "STRIKE"}
                </button>
              </TooltipTrigger>
              <TooltipContent className="bg-black/90 border-white/10 text-xs">
                Toggle strike simulation mode
              </TooltipContent>
            </Tooltip>
          </div>

          {/* Center: Commodity Layers + Timeline */}
          <div className="flex items-center gap-3">
            {/* Commodity Layers */}
            <div className="flex items-center gap-0.5 flex-wrap" data-testid="commodity-filters">
              {COMMODITY_LAYERS.map((layer) => {
                const Icon = layer.icon;
                return (
                  <Tooltip key={layer.value}>
                    <TooltipTrigger asChild>
                      <button
                        data-testid={`commodity-${layer.value}`}
                        onClick={() => onCommodityChange(layer.value)}
                        className={`flex items-center gap-1 px-2 py-1 text-[10px] uppercase tracking-wider transition-all ${
                          commodityFilter === layer.value
                            ? `${layer.color} bg-white/10 border border-white/20`
                            : "text-gray-500 hover:text-gray-300 border border-transparent"
                        }`}
                        style={{ fontFamily: "Rajdhani" }}
                      >
                        <Icon className="w-3 h-3" />
                        {layer.label}
                      </button>
                    </TooltipTrigger>
                    <TooltipContent className="bg-black/90 border-white/10 text-xs">
                      Filter: {layer.label}
                    </TooltipContent>
                  </Tooltip>
                );
              })}
            </div>

            <div className="w-px h-6 bg-white/10" />

            {/* Timeline */}
            <div className="flex items-center gap-1" data-testid="timeline-selector">
              <Clock className="w-3.5 h-3.5 text-gray-500 mr-1" />
              {TIMELINES.map((t) => (
                <button
                  key={t.value}
                  data-testid={`timeline-${t.value}`}
                  onClick={() => onTimelineChange(t.value)}
                  className={`px-2.5 py-1 text-xs font-bold tracking-wider transition-all ${
                    timeline === t.value
                      ? "text-[#00f3ff] bg-[#00f3ff]/10 border border-[#00f3ff]/30"
                      : "text-gray-500 hover:text-gray-300 border border-transparent"
                  }`}
                  style={{ fontFamily: "JetBrains Mono" }}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>

          {/* Right: Search + Currency + Auth */}
          <div className="flex items-center gap-3">
            {/* Search */}
            <Tooltip>
              <TooltipTrigger asChild>
                <button
                  data-testid="search-btn"
                  onClick={onSearchClick}
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs border border-white/20 text-gray-300 hover:text-[#00f3ff] hover:border-[#00f3ff]/40 transition-all"
                  style={{ fontFamily: "JetBrains Mono" }}
                >
                  <Search className="w-3.5 h-3.5" />
                  <span className="text-[10px] text-gray-500">Ctrl+K</span>
                </button>
              </TooltipTrigger>
              <TooltipContent className="bg-black/90 border-white/10 text-xs">Search countries</TooltipContent>
            </Tooltip>
            {/* Currency */}
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <button
                  data-testid="currency-selector"
                  className="flex items-center gap-1.5 px-3 py-1.5 text-xs border border-white/20 text-gray-300 hover:text-white hover:border-white/40 transition-all"
                  style={{ fontFamily: "JetBrains Mono" }}
                >
                  <DollarSign className="w-3.5 h-3.5" />
                  {currency}
                  <ChevronDown className="w-3 h-3" />
                </button>
              </DropdownMenuTrigger>
              <DropdownMenuContent className="bg-black/95 border-white/10 backdrop-blur-xl">
                <DropdownMenuLabel className="text-xs text-gray-500 uppercase tracking-wider">Currency</DropdownMenuLabel>
                <DropdownMenuSeparator className="bg-white/10" />
                {CURRENCIES.map((c) => (
                  <DropdownMenuItem
                    key={c}
                    data-testid={`currency-${c}`}
                    onClick={() => onCurrencyChange(c)}
                    className="text-xs font-mono cursor-pointer hover:bg-white/10"
                  >
                    {c}
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>

            {/* Watchlist */}
            {user && (
              <Tooltip>
                <TooltipTrigger asChild>
                  <button
                    data-testid="watchlist-btn"
                    onClick={onWatchlistClick}
                    className="flex items-center gap-1.5 px-3 py-1.5 text-xs border border-white/20 text-gray-300 hover:text-[#ffcc00] hover:border-[#ffcc00]/40 transition-all"
                    style={{ fontFamily: "Rajdhani" }}
                  >
                    <Bookmark className="w-3.5 h-3.5" />
                    WATCHLIST
                  </button>
                </TooltipTrigger>
                <TooltipContent className="bg-black/90 border-white/10 text-xs">Saved trade routes</TooltipContent>
              </Tooltip>
            )}

            {/* Auth */}
            {user ? (
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <button
                    data-testid="user-menu-btn"
                    className="flex items-center gap-1.5 px-3 py-1.5 text-xs border border-[#00f3ff]/30 text-[#00f3ff] hover:bg-[#00f3ff]/10 transition-all"
                    style={{ fontFamily: "Rajdhani" }}
                  >
                    <User className="w-3.5 h-3.5" />
                    {user.name || user.email}
                  </button>
                </DropdownMenuTrigger>
                <DropdownMenuContent className="bg-black/95 border-white/10 backdrop-blur-xl">
                  <DropdownMenuLabel className="text-xs text-gray-500">{user.email}</DropdownMenuLabel>
                  <DropdownMenuSeparator className="bg-white/10" />
                  <DropdownMenuItem onClick={onLogout} className="text-xs text-red-400 cursor-pointer hover:bg-red-500/10">
                    <LogOut className="w-3.5 h-3.5 mr-2" />
                    Logout
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            ) : (
              <button
                data-testid="login-btn"
                onClick={onAuthClick}
                className="flex items-center gap-1.5 px-4 py-1.5 text-xs font-bold uppercase tracking-wider bg-[#00f3ff] text-black hover:bg-white transition-all"
                style={{ fontFamily: "Rajdhani", boxShadow: "0 0 15px rgba(0,243,255,0.3)" }}
              >
                <LogIn className="w-3.5 h-3.5" />
                LOGIN
              </button>
            )}
          </div>
        </div>

        {/* Strike mode indicator bar */}
        {isStrikeMode && (
          <motion.div
            initial={{ scaleX: 0 }}
            animate={{ scaleX: 1 }}
            className="h-0.5 bg-gradient-to-r from-transparent via-red-500 to-transparent"
          />
        )}
      </motion.div>
    </TooltipProvider>
  );
}
