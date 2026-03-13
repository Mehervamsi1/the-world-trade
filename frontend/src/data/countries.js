// Country coordinates for 3D globe positioning
export function latLngToVector3(lat, lng, radius = 2) {
  const phi = (90 - lat) * (Math.PI / 180);
  const theta = (lng + 180) * (Math.PI / 180);
  const x = -(radius * Math.sin(phi) * Math.cos(theta));
  const z = radius * Math.sin(phi) * Math.sin(theta);
  const y = radius * Math.cos(phi);
  return [x, y, z];
}

export function generateArcPoints(from, to, radius = 2, segments = 64) {
  const fromVec = latLngToVector3(from.lat, from.lng, radius);
  const toVec = latLngToVector3(to.lat, to.lng, radius);
  const points = [];
  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    const x = fromVec[0] * (1 - t) + toVec[0] * t;
    const y = fromVec[1] * (1 - t) + toVec[1] * t;
    const z = fromVec[2] * (1 - t) + toVec[2] * t;
    const len = Math.sqrt(x * x + y * y + z * z);
    const elevation = 1 + 0.18 * Math.sin(Math.PI * t);
    const scale = (radius * elevation) / len;
    points.push([x * scale, y * scale, z * scale]);
  }
  return points;
}

export const COUNTRY_POSITIONS = {
  // Major economies
  US: { lat: 39.8, lng: -98.6, name: "United States" },
  CN: { lat: 35.0, lng: 105.0, name: "China" },
  DE: { lat: 51.2, lng: 10.4, name: "Germany" },
  JP: { lat: 36.2, lng: 138.3, name: "Japan" },
  GB: { lat: 54.0, lng: -2.5, name: "United Kingdom" },
  IN: { lat: 22.0, lng: 78.0, name: "India" },
  FR: { lat: 46.6, lng: 2.3, name: "France" },
  KR: { lat: 36.5, lng: 127.8, name: "South Korea" },
  BR: { lat: -14.2, lng: -51.9, name: "Brazil" },
  CA: { lat: 56.1, lng: -106.3, name: "Canada" },
  AU: { lat: -25.3, lng: 133.8, name: "Australia" },
  RU: { lat: 61.5, lng: 105.3, name: "Russia" },
  SA: { lat: 24.7, lng: 46.7, name: "Saudi Arabia" },
  SG: { lat: 1.3, lng: 103.8, name: "Singapore" },
  AE: { lat: 24.5, lng: 54.4, name: "UAE" },
  TW: { lat: 23.7, lng: 121.0, name: "Taiwan" },
  MX: { lat: 23.6, lng: -102.6, name: "Mexico" },
  NL: { lat: 52.1, lng: 5.3, name: "Netherlands" },
  TR: { lat: 39.0, lng: 35.2, name: "Turkey" },
  EG: { lat: 26.8, lng: 30.8, name: "Egypt" },
  // Additional countries
  IT: { lat: 42.5, lng: 12.6, name: "Italy" },
  ES: { lat: 40.5, lng: -3.7, name: "Spain" },
  PL: { lat: 52.0, lng: 19.1, name: "Poland" },
  SE: { lat: 62.0, lng: 15.0, name: "Sweden" },
  NO: { lat: 64.0, lng: 12.0, name: "Norway" },
  CH: { lat: 46.8, lng: 8.2, name: "Switzerland" },
  ID: { lat: -5.0, lng: 120.0, name: "Indonesia" },
  TH: { lat: 15.9, lng: 101.0, name: "Thailand" },
  VN: { lat: 14.1, lng: 108.3, name: "Vietnam" },
  MY: { lat: 4.2, lng: 101.7, name: "Malaysia" },
  PH: { lat: 12.9, lng: 122.0, name: "Philippines" },
  ZA: { lat: -30.6, lng: 22.9, name: "South Africa" },
  NG: { lat: 9.1, lng: 8.7, name: "Nigeria" },
  KE: { lat: -0.0, lng: 37.9, name: "Kenya" },
  AR: { lat: -38.4, lng: -63.6, name: "Argentina" },
  CL: { lat: -35.7, lng: -71.5, name: "Chile" },
  CO: { lat: 4.6, lng: -74.1, name: "Colombia" },
  PE: { lat: -9.2, lng: -75.0, name: "Peru" },
  IL: { lat: 31.0, lng: 34.8, name: "Israel" },
  QA: { lat: 25.4, lng: 51.2, name: "Qatar" },
  PK: { lat: 30.4, lng: 69.3, name: "Pakistan" },
  BD: { lat: 23.7, lng: 90.4, name: "Bangladesh" },
  NZ: { lat: -40.9, lng: 174.9, name: "New Zealand" },
  UA: { lat: 48.4, lng: 31.2, name: "Ukraine" },
  IR: { lat: 32.4, lng: 53.7, name: "Iran" },
  IQ: { lat: 33.2, lng: 43.7, name: "Iraq" },
};
