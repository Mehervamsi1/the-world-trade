import React, { useState, useMemo } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Search, X, Globe, MapPin } from "lucide-react";
import { ScrollArea } from "@/components/ui/scroll-area";

export default function CountrySearch({ countries, onSelect, isOpen, onClose }) {
  const [query, setQuery] = useState("");

  const filtered = useMemo(() => {
    if (!query.trim()) return countries;
    const q = query.toLowerCase();
    return countries.filter(c =>
      c.name.toLowerCase().includes(q) ||
      c.code.toLowerCase().includes(q) ||
      c.region.toLowerCase().includes(q)
    );
  }, [countries, query]);

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm"
          />
          <motion.div
            initial={{ opacity: 0, y: -20, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -20, scale: 0.97 }}
            transition={{ type: "spring", damping: 25 }}
            className="fixed top-20 left-1/2 -translate-x-1/2 z-50 w-[560px] glass-panel overflow-hidden"
            data-testid="country-search"
          >
            {/* Search input */}
            <div className="flex items-center gap-3 p-4 border-b border-white/10">
              <Search className="w-5 h-5 text-[#00f3ff]" />
              <input
                autoFocus
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search countries, regions..."
                data-testid="country-search-input"
                className="flex-1 bg-transparent text-white placeholder-gray-500 text-sm outline-none"
                style={{ fontFamily: "JetBrains Mono" }}
              />
              <button onClick={onClose} className="text-gray-500 hover:text-white">
                <X className="w-4 h-4" />
              </button>
            </div>

            {/* Results */}
            <ScrollArea className="max-h-[400px]">
              <div className="p-2">
                {filtered.length === 0 ? (
                  <div className="text-xs text-gray-500 text-center py-6 font-mono">No matching countries</div>
                ) : (
                  filtered.map((c, i) => (
                    <motion.button
                      key={c.code}
                      initial={{ opacity: 0, x: -10 }}
                      animate={{ opacity: 1, x: 0 }}
                      transition={{ delay: i * 0.02 }}
                      onClick={() => { onSelect(c.code); onClose(); setQuery(""); }}
                      className="w-full flex items-center justify-between px-4 py-2.5 text-left hover:bg-white/5 transition-colors group"
                      data-testid={`country-result-${c.code}`}
                    >
                      <div className="flex items-center gap-3">
                        <div className="w-8 h-8 border border-white/10 bg-white/5 flex items-center justify-center text-[10px] font-mono text-[#00f3ff] font-bold group-hover:border-[#00f3ff]/40 transition-colors">
                          {c.code}
                        </div>
                        <div>
                          <div className="text-sm text-white font-medium">{c.name}</div>
                          <div className="text-[10px] text-gray-500 font-mono flex items-center gap-2">
                            <MapPin className="w-2.5 h-2.5" />
                            {c.region}
                          </div>
                        </div>
                      </div>
                      <div className="text-right">
                        <div className="text-xs text-gray-300 font-mono">${c.gdp.toLocaleString()}B</div>
                        <div className="text-[10px] text-gray-500 font-mono">GDP</div>
                      </div>
                    </motion.button>
                  ))
                )}
              </div>
            </ScrollArea>

            {/* Footer with count */}
            <div className="px-4 py-2 border-t border-white/10 flex items-center justify-between">
              <span className="text-[10px] text-gray-500 font-mono">{filtered.length} countries</span>
              <span className="text-[10px] text-gray-600 font-mono">ESC to close</span>
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
