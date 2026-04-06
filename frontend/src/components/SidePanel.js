import React, { useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { X, TrendingUp, TrendingDown, AlertTriangle, Ship, Plane, Truck, ExternalLink, Bookmark, BookmarkCheck } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api } from "@/lib/api";

const RouteIcon = ({ type }) => {
  if (type === "air") return <Plane className="w-3 h-3 text-[#00f3ff]" />;
  if (type === "sea") return <Ship className="w-3 h-3 text-[#007aff]" />;
  return <Truck className="w-3 h-3 text-[#ffcc00]" />;
};

const SeverityBadge = ({ level }) => {
  const colors = {
    critical: "bg-red-500/20 text-red-400 border-red-500/30",
    high: "bg-orange-500/20 text-orange-400 border-orange-500/30",
    moderate: "bg-yellow-500/20 text-yellow-400 border-yellow-500/30",
    low: "bg-green-500/20 text-green-400 border-green-500/30",
  };
  return (
    <span className={`inline-flex items-center px-1.5 py-0.5 text-[10px] font-mono uppercase tracking-wider border ${colors[level] || colors.low}`}>
      {level}
    </span>
  );
};

export default function SidePanel({ country, isOpen, onClose, currency, fxRate, user, tradeRoutes, timeline }) {
  const [news, setNews] = useState(null);
  const [newsLoading, setNewsLoading] = useState(false);
  const [watchlistAdded, setWatchlistAdded] = useState({});

  useEffect(() => {
    if (country && isOpen) {
      fetchNews(country.code);
    }
  }, [country, isOpen]);

  const fetchNews = async (code) => {
    setNewsLoading(true);
    try {
      const res = await api.getNews(code);
      setNews(res.data);
    } catch (e) {
      console.error("News fetch error:", e);
      setNews(null);
    }
    setNewsLoading(false);
  };

  const convertCurrency = (valueInBillions) => {
    if (!fxRate || currency === "USD") return `$${valueInBillions.toFixed(1)}B`;
    const converted = valueInBillions * fxRate;
    const symbols = { EUR: "\u20ac", GBP: "\u00a3", JPY: "\u00a5", CNY: "\u00a5", INR: "\u20b9", KRW: "\u20a9", BRL: "R$", AUD: "A$", CAD: "C$", SGD: "S$" };
    return `${symbols[currency] || currency}${converted.toFixed(1)}B`;
  };

  const addToWatchlist = async (routeFrom, routeTo, commodity) => {
    if (!user) return;
    try {
      await api.addWatchlist({ name: `${routeFrom} → ${routeTo}`, route_from: routeFrom, route_to: routeTo, commodity });
      setWatchlistAdded(prev => ({ ...prev, [`${routeFrom}-${routeTo}`]: true }));
    } catch (e) {
      console.error("Watchlist error:", e);
    }
  };

  if (!country) return null;

  const countryRoutes = tradeRoutes.filter(r => r.from === country.code || r.to === country.code);

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          initial={{ x: 420, opacity: 0 }}
          animate={{ x: 0, opacity: 1 }}
          exit={{ x: 420, opacity: 0 }}
          transition={{ type: "spring", damping: 25, stiffness: 200 }}
          className="fixed top-14 right-0 bottom-0 w-[400px] z-40 glass-panel overflow-hidden"
          data-testid="side-panel"
        >
          {/* Header */}
          <div className="p-4 border-b border-white/10">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-xl font-bold tracking-wide uppercase" style={{ fontFamily: "Rajdhani" }} data-testid="country-name">
                  {country.name}
                </h2>
                <div className="flex items-center gap-2 mt-1">
                  <Badge variant="outline" className="text-[10px] font-mono border-white/20 text-gray-400">{country.code}</Badge>
                  <Badge variant="outline" className="text-[10px] font-mono border-white/20 text-gray-400">{country.region}</Badge>
                  {news && news.warning_level !== "low" && (
                    <Badge className={`text-[10px] font-mono ${
                      news.warning_level === "critical" ? "bg-red-500/20 text-red-400 border-red-500/30" :
                      news.warning_level === "high" ? "bg-orange-500/20 text-orange-400 border-orange-500/30" :
                      "bg-yellow-500/20 text-yellow-400 border-yellow-500/30"
                    }`}>
                      <AlertTriangle className="w-3 h-3 mr-1" />
                      {news.warning_level}
                    </Badge>
                  )}
                </div>
              </div>
              <button onClick={onClose} data-testid="close-panel-btn" className="p-1 text-gray-500 hover:text-white transition-colors">
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Key Metrics */}
            <div className="grid grid-cols-3 gap-3 mt-4">
              <div className="p-2 border border-white/10 bg-white/5">
                <div className="text-[10px] text-gray-500 uppercase tracking-wider font-mono">GDP</div>
                <div className="text-sm font-bold text-white font-mono" data-testid="country-gdp">{convertCurrency(country.gdp)}</div>
              </div>
              <div className="p-2 border border-white/10 bg-white/5">
                <div className="text-[10px] text-gray-500 uppercase tracking-wider font-mono">EXPORTS</div>
                <div className="text-sm font-bold text-[#00f3ff] font-mono" data-testid="country-exports">
                  <TrendingUp className="w-3 h-3 inline mr-1" />
                  {convertCurrency(country.exports?.total || 0)}
                </div>
              </div>
              <div className="p-2 border border-white/10 bg-white/5">
                <div className="text-[10px] text-gray-500 uppercase tracking-wider font-mono">IMPORTS</div>
                <div className="text-sm font-bold text-[#ffcc00] font-mono" data-testid="country-imports">
                  <TrendingDown className="w-3 h-3 inline mr-1" />
                  {convertCurrency(country.imports?.total || 0)}
                </div>
              </div>
            </div>
          </div>

          {/* Tabs */}
          <Tabs defaultValue="trade" className="flex-1">
            <TabsList className="w-full rounded-none bg-transparent border-b border-white/10 p-0 h-auto">
              <TabsTrigger value="trade" className="flex-1 rounded-none py-2 text-xs uppercase tracking-wider font-bold data-[state=active]:bg-transparent data-[state=active]:text-[#00f3ff] data-[state=active]:border-b-2 data-[state=active]:border-[#00f3ff] data-[state=active]:shadow-none" style={{ fontFamily: "Rajdhani" }} data-testid="tab-trade">
                Trade
              </TabsTrigger>
              <TabsTrigger value="commodities" className="flex-1 rounded-none py-2 text-xs uppercase tracking-wider font-bold data-[state=active]:bg-transparent data-[state=active]:text-[#ffcc00] data-[state=active]:border-b-2 data-[state=active]:border-[#ffcc00] data-[state=active]:shadow-none" style={{ fontFamily: "Rajdhani" }} data-testid="tab-commodities">
                Commodities
              </TabsTrigger>
              <TabsTrigger value="news" className="flex-1 rounded-none py-2 text-xs uppercase tracking-wider font-bold data-[state=active]:bg-transparent data-[state=active]:text-[#007aff] data-[state=active]:border-b-2 data-[state=active]:border-[#007aff] data-[state=active]:shadow-none" style={{ fontFamily: "Rajdhani" }} data-testid="tab-news">
                News
              </TabsTrigger>
            </TabsList>

            <ScrollArea className="h-[calc(100vh-280px)]">
              {/* Trade Tab */}
              <TabsContent value="trade" className="p-4 mt-0">
                <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mb-3">Active Trade Routes</h3>
                <div className="space-y-2">
                  {countryRoutes.map((route, i) => (
                    <motion.div
                      key={i}
                      initial={{ opacity: 0, x: 20 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: i * 0.05 }}
                      className="flex items-center justify-between p-2.5 border border-white/10 bg-white/5 hover:border-white/20 transition-colors group"
                      data-testid={`trade-route-${i}`}
                    >
                      <div className="flex items-center gap-2">
                        <RouteIcon type={route.type} />
                        <div>
                          <div className="text-xs font-mono text-white">
                            {route.from} <span className="text-gray-500">→</span> {route.to}
                          </div>
                          <div className="text-[10px] text-gray-500">{route.commodity}</div>
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-mono text-[#00f3ff]">{convertCurrency(route.volume)}</span>
                        {user && (
                          <button
                            onClick={() => addToWatchlist(route.from, route.to, route.commodity)}
                            className="opacity-0 group-hover:opacity-100 transition-opacity"
                            data-testid={`watchlist-add-${i}`}
                          >
                            {watchlistAdded[`${route.from}-${route.to}`] ? (
                              <BookmarkCheck className="w-3.5 h-3.5 text-[#ffcc00]" />
                            ) : (
                              <Bookmark className="w-3.5 h-3.5 text-gray-500 hover:text-[#ffcc00]" />
                            )}
                          </button>
                        )}
                      </div>
                    </motion.div>
                  ))}
                  {countryRoutes.length === 0 && (
                    <div className="text-xs text-gray-500 text-center py-4">No active routes</div>
                  )}
                </div>

                {/* Top Trade Partners */}
                <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mt-6 mb-3">Top Partners</h3>
                <div className="flex flex-wrap gap-1.5">
                  {(country.trade_partners || []).slice(0, 8).map((p) => (
                    <Badge key={p} variant="outline" className="text-[10px] font-mono border-white/20 text-gray-300 hover:border-[#00f3ff]/50 hover:text-[#00f3ff] cursor-pointer transition-colors">
                      {p}
                    </Badge>
                  ))}
                </div>
              </TabsContent>

              {/* Commodities Tab */}
              <TabsContent value="commodities" className="p-4 mt-0">
                <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mb-3">Commodity Exposure</h3>
                {country.commodities && Object.entries(country.commodities).map(([key, value]) => {
                  const colors = { oil: "#ff6b00", energy: "#ff3b30", semiconductors: "#00f3ff", grain: "#ffcc00", metals: "#007aff", vehicles: "#a855f7", pharma: "#34d399", tech: "#ec4899" };
                  return (
                    <div key={key} className="mb-3">
                      <div className="flex items-center justify-between mb-1">
                        <span className="text-xs uppercase tracking-wider font-mono" style={{ color: colors[key] }}>{key}</span>
                        <span className="text-xs font-mono text-gray-400">{(value * 100).toFixed(0)}%</span>
                      </div>
                      <div className="h-1.5 bg-white/5 overflow-hidden">
                        <motion.div
                          initial={{ width: 0 }}
                          animate={{ width: `${value * 100}%` }}
                          transition={{ duration: 0.8, ease: "easeOut" }}
                          className="h-full"
                          style={{ backgroundColor: colors[key] }}
                        />
                      </div>
                    </div>
                  );
                })}

                <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mt-6 mb-3">Top Export Goods</h3>
                <div className="space-y-1">
                  {(country.exports?.top || []).map((item, i) => (
                    <div key={i} className="flex items-center gap-2 py-1 text-xs">
                      <span className="text-gray-500 font-mono w-4">{i + 1}.</span>
                      <span className="text-gray-300">{item}</span>
                    </div>
                  ))}
                </div>

                <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mt-4 mb-3">Top Import Goods</h3>
                <div className="space-y-1">
                  {(country.imports?.top || []).map((item, i) => (
                    <div key={i} className="flex items-center gap-2 py-1 text-xs">
                      <span className="text-gray-500 font-mono w-4">{i + 1}.</span>
                      <span className="text-gray-300">{item}</span>
                    </div>
                  ))}
                </div>
              </TabsContent>

              {/* News Tab */}
              <TabsContent value="news" className="p-4 mt-0">
                {newsLoading ? (
                  <div className="space-y-3">
                    {[1, 2, 3].map(i => (
                      <div key={i} className="animate-pulse">
                        <div className="h-4 bg-white/5 rounded w-3/4 mb-2" />
                        <div className="h-3 bg-white/5 rounded w-1/2" />
                      </div>
                    ))}
                  </div>
                ) : news ? (
                  <>
                    {/* Volatility Score */}
                    <div className="flex items-center justify-between p-3 border border-white/10 bg-white/5 mb-4">
                      <div>
                        <div className="text-[10px] text-gray-500 uppercase tracking-wider font-mono">Volatility Score</div>
                        <div className={`text-lg font-bold font-mono ${
                          news.volatility_score > 0.6 ? "text-red-400" :
                          news.volatility_score > 0.3 ? "text-yellow-400" : "text-green-400"
                        }`} data-testid="volatility-score">
                          {news.volatility_score.toFixed(2)}
                        </div>
                      </div>
                      <div className="text-right">
                        <div className="text-[10px] text-gray-500 uppercase tracking-wider font-mono">Negative %</div>
                        <div className="text-lg font-bold font-mono text-gray-300">{news.negative_percentage}%</div>
                      </div>
                      <SeverityBadge level={news.warning_level} />
                    </div>

                    {/* Articles */}
                    <div className="space-y-2">
                      {news.articles.map((article, i) => (
                        <motion.a
                          key={i}
                          href={article.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          initial={{ opacity: 0, y: 10 }}
                          animate={{ opacity: 1, y: 0 }}
                          transition={{ delay: i * 0.05 }}
                          className="block p-2.5 border border-white/10 bg-white/5 hover:border-white/20 transition-colors"
                          data-testid={`news-article-${i}`}
                        >
                          <div className="flex items-start justify-between gap-2">
                            <div className="flex-1">
                              <div className="text-xs text-white leading-relaxed line-clamp-2">{article.title}</div>
                              <div className="flex items-center gap-2 mt-1.5">
                                <span className={`text-[10px] font-mono uppercase ${
                                  article.sentiment === "positive" ? "text-green-400" :
                                  article.sentiment === "negative" ? "text-red-400" : "text-gray-400"
                                }`}>
                                  {article.sentiment} ({article.compound_score})
                                </span>
                                <span className="text-[10px] text-gray-600">{article.source}</span>
                              </div>
                            </div>
                            <ExternalLink className="w-3 h-3 text-gray-600 flex-shrink-0 mt-0.5" />
                          </div>
                        </motion.a>
                      ))}
                    </div>
                  </>
                ) : (
                  <div className="text-xs text-gray-500 text-center py-8">No news data available</div>
                )}
              </TabsContent>
            </ScrollArea>
          </Tabs>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
