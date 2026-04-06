import axios from "axios";

const API = `${process.env.REACT_APP_BACKEND_URL}/api`;

export const api = {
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

  // Commodities
  getCommodities: () => axios.get(`${API}/commodities`),
};
