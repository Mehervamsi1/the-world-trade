import React, { useEffect, useState, useRef } from "react";
import { motion } from "framer-motion";
import { api } from "@/lib/api";

const MAJOR_COUNTRIES = ["US", "CN", "DE", "JP", "GB", "IN", "RU", "SA", "KR", "BR"];

export default function NewsTicker() {
  const [newsItems, setNewsItems] = useState([]);
  const scrollRef = useRef(null);

  useEffect(() => {
    fetchAllNews();
    const interval = setInterval(fetchAllNews, 600000); // refresh every 10min
    return () => clearInterval(interval);
  }, []);

  const fetchAllNews = async () => {
    const allNews = [];
    // Fetch for a few key countries
    for (const code of MAJOR_COUNTRIES.slice(0, 3)) {
      try {
        const res = await api.getNews(code);
        if (res.data?.articles) {
          res.data.articles.slice(0, 3).forEach(a => {
            allNews.push({ ...a, country: code });
          });
        }
      } catch (e) {
        // Silent fail
      }
    }
    if (allNews.length > 0) setNewsItems(allNews);
  };

  if (newsItems.length === 0) {
    return (
      <div
        className="fixed bottom-0 left-0 right-0 z-30 glass-panel py-2 px-4"
        data-testid="news-ticker"
      >
        <div className="flex items-center gap-4">
          <span className="text-[10px] font-bold uppercase tracking-wider text-[#00f3ff] whitespace-nowrap" style={{ fontFamily: "Rajdhani" }}>
            LIVE FEED
          </span>
          <span className="text-xs text-gray-500 font-mono">Loading geopolitical intelligence...</span>
        </div>
      </div>
    );
  }

  return (
    <div
      className="fixed bottom-0 left-0 right-0 z-30 glass-panel py-2 overflow-hidden"
      data-testid="news-ticker"
    >
      <div className="flex items-center">
        <div className="flex-shrink-0 px-3 border-r border-white/10">
          <span className="text-[10px] font-bold uppercase tracking-wider text-[#00f3ff]" style={{ fontFamily: "Rajdhani" }}>
            LIVE FEED
          </span>
        </div>
        <div className="overflow-hidden flex-1">
          <div ref={scrollRef} className="flex items-center gap-8 ticker-scroll whitespace-nowrap">
            {[...newsItems, ...newsItems].map((item, i) => (
              <span key={i} className="inline-flex items-center gap-2 text-xs">
                <span className="font-mono text-gray-500">[{item.country}]</span>
                <span className={`w-1.5 h-1.5 rounded-full ${
                  item.sentiment === "positive" ? "bg-green-400" :
                  item.sentiment === "negative" ? "bg-red-400" : "bg-gray-400"
                }`} />
                <span className="text-gray-300">{item.title?.substring(0, 80)}</span>
                <span className={`font-mono text-[10px] ${
                  item.sentiment === "positive" ? "text-green-400" :
                  item.sentiment === "negative" ? "text-red-400" : "text-gray-500"
                }`}>
                  {item.compound_score > 0 ? "+" : ""}{item.compound_score}
                </span>
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
