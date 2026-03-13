import React, { useEffect, useState, useRef } from "react";
import { api } from "@/lib/api";
import { Radio, TrendingUp, TrendingDown, Minus } from "lucide-react";

const MAJOR_COUNTRIES = ["US", "CN", "DE", "JP", "GB", "IN", "RU", "SA", "KR", "BR"];

const SentimentIcon = ({ sentiment }) => {
  if (sentiment === "positive") return <TrendingUp className="w-4 h-4 text-green-400 flex-shrink-0" />;
  if (sentiment === "negative") return <TrendingDown className="w-4 h-4 text-red-400 flex-shrink-0" />;
  return <Minus className="w-4 h-4 text-gray-500 flex-shrink-0" />;
};

export default function NewsTicker() {
  const [newsItems, setNewsItems] = useState([]);
  const scrollRef = useRef(null);

  useEffect(() => {
    fetchAllNews();
    const interval = setInterval(fetchAllNews, 600000);
    return () => clearInterval(interval);
  }, []);

  const fetchAllNews = async () => {
    const allNews = [];
    for (const code of MAJOR_COUNTRIES.slice(0, 5)) {
      try {
        const res = await api.getNews(code);
        if (res.data?.articles) {
          res.data.articles.slice(0, 3).forEach(a => {
            allNews.push({ ...a, country: code, warning: res.data.warning_level });
          });
        }
      } catch (e) { /* silent */ }
    }
    if (allNews.length > 0) setNewsItems(allNews);
  };

  if (newsItems.length === 0) {
    return (
      <div className="fixed bottom-0 left-0 right-0 z-30 glass-panel py-3 px-6" data-testid="news-ticker">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2 flex-shrink-0">
            <Radio className="w-4 h-4 text-[#00f3ff] animate-pulse" />
            <span className="text-sm font-bold uppercase tracking-widest text-[#00f3ff]" style={{ fontFamily: "Rajdhani" }}>
              LIVE INTEL
            </span>
          </div>
          <span className="text-sm text-gray-400 font-mono">Scanning geopolitical feeds...</span>
        </div>
      </div>
    );
  }

  return (
    <div className="fixed bottom-0 left-0 right-0 z-30 glass-panel overflow-hidden" data-testid="news-ticker">
      {/* Top border glow */}
      <div className="h-px bg-gradient-to-r from-transparent via-[#00f3ff]/40 to-transparent" />
      
      <div className="flex items-center py-3">
        {/* Label */}
        <div className="flex-shrink-0 px-5 border-r border-white/10 flex items-center gap-2">
          <Radio className="w-4 h-4 text-[#00f3ff] animate-pulse" />
          <span className="text-sm font-bold uppercase tracking-widest text-[#00f3ff]" style={{ fontFamily: "Rajdhani" }}>
            LIVE INTEL
          </span>
        </div>

        {/* Scrolling content */}
        <div className="overflow-hidden flex-1">
          <div ref={scrollRef} className="flex items-center gap-10 ticker-scroll whitespace-nowrap px-4">
            {[...newsItems, ...newsItems].map((item, i) => (
              <span key={i} className="inline-flex items-center gap-3 text-sm">
                {/* Country badge */}
                <span className={`px-2 py-0.5 text-xs font-mono font-bold tracking-wider border ${
                  item.warning === "critical" ? "border-red-500/50 text-red-400 bg-red-500/10" :
                  item.warning === "high" ? "border-orange-500/50 text-orange-400 bg-orange-500/10" :
                  "border-white/20 text-gray-300 bg-white/5"
                }`}>
                  {item.country}
                </span>

                {/* Sentiment indicator */}
                <SentimentIcon sentiment={item.sentiment} />

                {/* Headline */}
                <span className="text-gray-200 text-sm">{item.title?.substring(0, 90)}</span>

                {/* Score */}
                <span className={`font-mono text-xs font-bold px-1.5 py-0.5 ${
                  item.sentiment === "positive" ? "text-green-400 bg-green-500/10" :
                  item.sentiment === "negative" ? "text-red-400 bg-red-500/10" : 
                  "text-gray-500 bg-white/5"
                }`}>
                  {item.compound_score > 0 ? "+" : ""}{item.compound_score}
                </span>

                {/* Separator */}
                <span className="text-gray-700 mx-2">|</span>
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
