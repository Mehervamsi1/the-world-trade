import React, { useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { X, Bookmark, Trash2 } from "lucide-react";
import { ScrollArea } from "@/components/ui/scroll-area";
import { api } from "@/lib/api";
import { toast } from "sonner";

export default function WatchlistPanel({ isOpen, onClose, user }) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (isOpen && user) fetchWatchlist();
  }, [isOpen, user]);

  const fetchWatchlist = async () => {
    setLoading(true);
    try {
      const res = await api.getWatchlist();
      setItems(res.data);
    } catch (e) {
      console.error("Watchlist error:", e);
    }
    setLoading(false);
  };

  const deleteItem = async (id) => {
    try {
      await api.deleteWatchlist(id);
      setItems(prev => prev.filter(i => i.id !== id));
      toast.success("Removed from watchlist");
    } catch (e) {
      toast.error("Failed to remove");
    }
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <motion.div
          initial={{ x: 420, opacity: 0 }}
          animate={{ x: 0, opacity: 1 }}
          exit={{ x: 420, opacity: 0 }}
          transition={{ type: "spring", damping: 25, stiffness: 200 }}
          className="fixed top-14 right-0 bottom-0 w-[360px] z-40 glass-panel overflow-hidden"
          data-testid="watchlist-panel"
        >
          <div className="p-4 border-b border-white/10">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Bookmark className="w-5 h-5 text-[#ffcc00]" />
                <h2 className="text-lg font-bold tracking-wider uppercase" style={{ fontFamily: "Rajdhani" }}>
                  WATCHLIST
                </h2>
              </div>
              <button onClick={onClose} className="p-1 text-gray-500 hover:text-white" data-testid="close-watchlist-btn">
                <X className="w-5 h-5" />
              </button>
            </div>
          </div>

          <ScrollArea className="h-[calc(100vh-110px)]">
            <div className="p-4 space-y-2">
              {loading ? (
                <div className="text-xs text-gray-500 text-center py-8 font-mono">Loading...</div>
              ) : items.length === 0 ? (
                <div className="text-xs text-gray-500 text-center py-8">
                  <Bookmark className="w-8 h-8 mx-auto mb-2 text-gray-600" />
                  <p>No saved routes yet</p>
                  <p className="text-[10px] mt-1 text-gray-600">Click the bookmark icon on trade routes to save them</p>
                </div>
              ) : (
                items.map((item, i) => (
                  <motion.div
                    key={item.id}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: i * 0.05 }}
                    className="flex items-center justify-between p-3 border border-white/10 bg-white/5 group hover:border-[#ffcc00]/30 transition-colors"
                    data-testid={`watchlist-item-${i}`}
                  >
                    <div>
                      <div className="text-xs font-mono text-white">{item.name}</div>
                      <div className="text-[10px] text-gray-500 mt-0.5">
                        {item.route_from} → {item.route_to} | {item.commodity}
                      </div>
                    </div>
                    <button
                      onClick={() => deleteItem(item.id)}
                      className="opacity-0 group-hover:opacity-100 p-1 text-red-400 hover:text-red-300 transition-all"
                      data-testid={`watchlist-delete-${i}`}
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </motion.div>
                ))
              )}
            </div>
          </ScrollArea>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
