import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { X, Mail, Lock, User } from "lucide-react";
import { api } from "@/lib/api";
import { toast } from "sonner";

export default function AuthModal({ isOpen, onClose, onLogin }) {
  const [isRegister, setIsRegister] = useState(false);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    try {
      if (isRegister) {
        const res = await api.register({ email, password, name: name || "Analyst" });
        localStorage.setItem("aegis_token", res.data.token);
        onLogin(res.data.user);
        toast.success("Account created successfully");
      } else {
        const res = await api.login({ email, password });
        localStorage.setItem("aegis_token", res.data.token);
        onLogin(res.data.user);
        toast.success("Welcome back");
      }
      onClose();
    } catch (e) {
      const msg = e.response?.data?.detail || "Authentication failed";
      toast.error(msg);
    }
    setLoading(false);
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <>
          {/* Backdrop */}
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
            className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm"
          />
          {/* Modal */}
          <motion.div
            initial={{ opacity: 0, scale: 0.95, y: 20 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: 20 }}
            className="fixed top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 z-50 w-[380px] glass-panel p-6"
            data-testid="auth-modal"
          >
            <div className="flex items-center justify-between mb-6">
              <h2 className="text-xl font-bold tracking-wider uppercase" style={{ fontFamily: "Rajdhani" }}>
                {isRegister ? "CREATE ACCOUNT" : "SIGN IN"}
              </h2>
              <button onClick={onClose} className="text-gray-500 hover:text-white transition-colors" data-testid="auth-close-btn">
                <X className="w-5 h-5" />
              </button>
            </div>

            <form onSubmit={handleSubmit} className="space-y-4">
              {isRegister && (
                <div className="relative">
                  <User className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-600" />
                  <input
                    type="text"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Name"
                    data-testid="auth-name-input"
                    className="w-full bg-black/50 border border-white/10 text-white placeholder-gray-600 pl-10 pr-4 py-2.5 focus:border-[#00f3ff] focus:ring-1 focus:ring-[#00f3ff] outline-none text-sm"
                    style={{ fontFamily: "JetBrains Mono" }}
                  />
                </div>
              )}
              <div className="relative">
                <Mail className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-600" />
                <input
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="Email"
                  required
                  data-testid="auth-email-input"
                  className="w-full bg-black/50 border border-white/10 text-white placeholder-gray-600 pl-10 pr-4 py-2.5 focus:border-[#00f3ff] focus:ring-1 focus:ring-[#00f3ff] outline-none text-sm"
                  style={{ fontFamily: "JetBrains Mono" }}
                />
              </div>
              <div className="relative">
                <Lock className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-gray-600" />
                <input
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Password"
                  required
                  data-testid="auth-password-input"
                  className="w-full bg-black/50 border border-white/10 text-white placeholder-gray-600 pl-10 pr-4 py-2.5 focus:border-[#00f3ff] focus:ring-1 focus:ring-[#00f3ff] outline-none text-sm"
                  style={{ fontFamily: "JetBrains Mono" }}
                />
              </div>
              <button
                type="submit"
                disabled={loading}
                data-testid="auth-submit-btn"
                className="w-full py-2.5 text-sm font-bold uppercase tracking-wider bg-[#00f3ff] text-black hover:bg-white transition-all disabled:opacity-50"
                style={{ fontFamily: "Rajdhani", boxShadow: "0 0 15px rgba(0,243,255,0.3)" }}
              >
                {loading ? "PROCESSING..." : isRegister ? "CREATE ACCOUNT" : "SIGN IN"}
              </button>
            </form>

            <div className="mt-4 text-center">
              <button
                onClick={() => setIsRegister(!isRegister)}
                className="text-xs text-gray-500 hover:text-[#00f3ff] transition-colors"
                data-testid="auth-toggle-btn"
              >
                {isRegister ? "Already have an account? Sign in" : "Need an account? Register"}
              </button>
            </div>
          </motion.div>
        </>
      )}
    </AnimatePresence>
  );
}
