import axios from "axios";

const API = `${process.env.REACT_APP_BACKEND_URL}/api`;

const getAuthHeaders = () => {
  const token = localStorage.getItem("aegis_token");
  return token ? { Authorization: `Bearer ${token}` } : {};
};

export const api = {
  // Auth
  register: (data) => axios.post(`${API}/auth/register`, data),
  login: (data) => axios.post(`${API}/auth/login`, data),
  getMe: () => axios.get(`${API}/auth/me`, { headers: getAuthHeaders() }),

  // Countries
  getCountries: () => axios.get(`${API}/countries`),
  getCountry: (code) => axios.get(`${API}/countries/${code}`),

  // Trade Routes
  getTradeRoutes: (params) => axios.get(`${API}/trade-routes`, { params }),

  // Simulation
  simulateStrike: (data) => axios.post(`${API}/simulate/strike`, data),

  // News
  getNews: (countryCode) => axios.get(`${API}/news/${countryCode}`),

  // FX
  getFxRates: (base, targets) => axios.get(`${API}/fx/rates`, { params: { base, targets } }),

  // Bottlenecks
  getBottlenecks: () => axios.get(`${API}/bottlenecks`),

  // Watchlist
  getWatchlist: () => axios.get(`${API}/watchlist`, { headers: getAuthHeaders() }),
  addWatchlist: (data) => axios.post(`${API}/watchlist`, data, { headers: getAuthHeaders() }),
  deleteWatchlist: (id) => axios.delete(`${API}/watchlist/${id}`, { headers: getAuthHeaders() }),

  // Commodities
  getCommodities: () => axios.get(`${API}/commodities`),
};
