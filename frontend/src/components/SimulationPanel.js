import React from "react";
import { motion, AnimatePresence } from "framer-motion";
import { X, ArrowRight, AlertTriangle, TrendingDown, Shield, Anchor } from "lucide-react";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Badge } from "@/components/ui/badge";

const SeverityBar = ({ level }) => {
  const colors = { critical: "bg-red-500", high: "bg-orange-500", moderate: "bg-yellow-500", low: "bg-green-500" };
  const widths = { critical: "100%", high: "75%", moderate: "50%", low: "25%" };
  return (
    <div className="h-1 bg-white/5 w-16 overflow-hidden">
      <div className={`h-full ${colors[level]}`} style={{ width: widths[level] }} />
    </div>
  );
};

export default function SimulationPanel({ simulation, isOpen, onClose, currency, fxRate }) {
  if (!simulation) return null;

  const convertCurrency = (val) => {
    if (!fxRate || currency === "USD") return `$${val}B`;
    const converted = val * fxRate;
    const symbols = { EUR: "\u20ac", GBP: "\u00a3", JPY: "\u00a5", CNY: "\u00a5", INR: "\u20b9", KRW: "\u20a9", BRL: "R$", AUD: "A$", CAD: "C$" };
    return `${symbols[currency] || currency}${converted.toFixed(1)}B`;
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          initial={{ x: -420, opacity: 0 }}
          animate={{ x: 0, opacity: 1 }}
          exit={{ x: -420, opacity: 0 }}
          transition={{ type: "spring", damping: 25, stiffness: 200 }}
          className="fixed top-14 left-0 bottom-0 w-[400px] z-40 glass-panel overflow-hidden"
          data-testid="simulation-panel"
        >
          {/* Header */}
          <div className="p-4 border-b border-red-500/20 bg-red-500/5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <AlertTriangle className="w-5 h-5 text-red-400" />
                <h2 className="text-lg font-bold tracking-wider uppercase text-red-400" style={{ fontFamily: "Rajdhani" }}>
                  STRIKE SIMULATION
                </h2>
              </div>
              <button onClick={onClose} data-testid="close-simulation-btn" className="p-1 text-gray-500 hover:text-white">
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="flex items-center gap-2 mt-2">
              <Badge className="bg-red-500/20 text-red-400 border-red-500/30 text-[10px] font-mono">
                {simulation.target.name} ({simulation.target.code})
              </Badge>
              <Badge variant="outline" className="text-[10px] font-mono border-white/20 text-gray-400">
                {simulation.timeline}
              </Badge>
            </div>
          </div>

          <ScrollArea className="h-[calc(100vh-160px)]">
            <div className="p-4 space-y-5">
              {/* Direct Impact */}
              <div>
                <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mb-3 flex items-center gap-2">
                  <TrendingDown className="w-3.5 h-3.5 text-red-400" />
                  DIRECT IMPACT
                </h3>
                <div className="grid grid-cols-3 gap-2">
                  <div className="p-3 border border-red-500/20 bg-red-500/5">
                    <div className="text-[10px] text-gray-500 font-mono uppercase">Export Loss</div>
                    <div className="text-base font-bold text-red-400 font-mono" data-testid="export-loss">
                      {convertCurrency(simulation.direct_impact.export_loss_billion)}
                    </div>
                  </div>
                  <div className="p-3 border border-red-500/20 bg-red-500/5">
                    <div className="text-[10px] text-gray-500 font-mono uppercase">Import Loss</div>
                    <div className="text-base font-bold text-red-400 font-mono" data-testid="import-loss">
                      {convertCurrency(simulation.direct_impact.import_loss_billion)}
                    </div>
                  </div>
                  <div className="p-3 border border-red-500/20 bg-red-500/5">
                    <div className="text-[10px] text-gray-500 font-mono uppercase">Total</div>
                    <div className="text-base font-bold text-red-400 font-mono neon-text-red" data-testid="total-disruption">
                      {convertCurrency(simulation.direct_impact.total_trade_disruption)}
                    </div>
                  </div>
                </div>
              </div>

              {/* Cascade Effects */}
              <div>
                <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mb-3 flex items-center gap-2">
                  <Shield className="w-3.5 h-3.5 text-orange-400" />
                  CASCADE EFFECTS ({simulation.cascade_effects.length} countries)
                </h3>
                <div className="space-y-1.5">
                  {simulation.cascade_effects.slice(0, 8).map((effect, i) => (
                    <motion.div
                      key={i}
                      initial={{ opacity: 0, x: -20 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: i * 0.05 }}
                      className="flex items-center justify-between p-2 border border-white/10 bg-white/5 hover:border-white/20 transition-colors"
                      data-testid={`cascade-${i}`}
                    >
                      <div className="flex items-center gap-2">
                        <SeverityBar level={effect.severity} />
                        <div>
                          <div className="text-xs font-mono text-white">{effect.country_name}</div>
                          <div className="text-[10px] text-gray-500">{effect.commodity}</div>
                        </div>
                      </div>
                      <div className="text-right">
                        <div className="text-xs font-mono text-red-400">{convertCurrency(effect.estimated_cost_impact)}</div>
                        <div className="text-[10px] text-gray-500 font-mono">
                          dep: {(effect.dependency_weight * 100).toFixed(1)}%
                        </div>
                      </div>
                    </motion.div>
                  ))}
                </div>
              </div>

              {/* Bottleneck Impacts */}
              {simulation.bottleneck_impacts.length > 0 && (
                <div>
                  <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mb-3 flex items-center gap-2">
                    <Anchor className="w-3.5 h-3.5 text-blue-400" />
                    CHOKEPOINT EXPOSURE
                  </h3>
                  <div className="space-y-1.5">
                    {simulation.bottleneck_impacts.map((bn, i) => (
                      <div key={i} className="flex items-center justify-between p-2 border border-white/10 bg-white/5" data-testid={`bottleneck-${i}`}>
                        <div className="text-xs font-mono text-white">{bn.bottleneck}</div>
                        <div className="text-xs font-mono text-[#007aff]">${bn.daily_trade_at_risk}B/day at risk</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Commodities at Risk */}
              {simulation.commodities_at_risk.length > 0 && (
                <div>
                  <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mb-3">TOP COMMODITIES AT RISK</h3>
                  <div className="space-y-1.5">
                    {simulation.commodities_at_risk.map((c, i) => {
                      const colors = { energy: "#ff3b30", semiconductors: "#00f3ff", grain: "#ffcc00", metals: "#007aff" };
                      return (
                        <div key={i} className="flex items-center justify-between p-2 border border-white/10 bg-white/5" data-testid={`commodity-risk-${i}`}>
                          <div className="flex items-center gap-2">
                            <div className="w-2 h-2 rounded-full" style={{ backgroundColor: colors[c.category] || "#ffffff" }} />
                            <span className="text-xs font-mono uppercase text-white">{c.category}</span>
                          </div>
                          <div className="text-xs font-mono" style={{ color: colors[c.category] }}>
                            {convertCurrency(c.volume_at_risk)} ({c.routes_affected} routes)
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Total Estimated Cost */}
              <div className="p-4 border border-red-500/30 bg-red-500/10">
                <div className="text-xs text-gray-400 uppercase tracking-wider font-mono mb-1">TOTAL ESTIMATED GLOBAL COST</div>
                <div className="text-2xl font-bold text-red-400 font-mono neon-text-red" data-testid="total-global-cost">
                  {convertCurrency(simulation.total_estimated_cost)}
                </div>
                <div className="text-[10px] text-gray-500 font-mono mt-1">
                  {simulation.affected_countries} countries affected across {simulation.affected_routes} routes
                </div>
              </div>

              {/* Second Order */}
              {simulation.second_order_effects.length > 0 && (
                <div>
                  <h3 className="text-xs text-gray-500 uppercase tracking-wider font-mono mb-3">SECOND-ORDER SPILLOVER</h3>
                  <div className="space-y-1">
                    {simulation.second_order_effects.slice(0, 5).map((e, i) => (
                      <div key={i} className="flex items-center justify-between py-1.5 text-xs border-b border-white/5" data-testid={`second-order-${i}`}>
                        <div className="flex items-center gap-1 text-gray-400 font-mono">
                          <span className="text-white">{e.country_name}</span>
                          <ArrowRight className="w-3 h-3" />
                          <span className="text-gray-500">via {e.via_country}</span>
                        </div>
                        <span className="text-yellow-400 font-mono">{convertCurrency(e.estimated_spillover)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </ScrollArea>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
