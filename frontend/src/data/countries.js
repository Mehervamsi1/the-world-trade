// Country coordinates for 3D globe positioning
// lat/lng to 3D sphere coordinate conversion
export function latLngToVector3(lat, lng, radius = 2) {
  const phi = (90 - lat) * (Math.PI / 180);
  const theta = (lng + 180) * (Math.PI / 180);
  const x = -(radius * Math.sin(phi) * Math.cos(theta));
  const z = radius * Math.sin(phi) * Math.sin(theta);
  const y = radius * Math.cos(phi);
  return [x, y, z];
}

// Generate arc points between two lat/lng positions
export function generateArcPoints(from, to, radius = 2, segments = 64) {
  const fromVec = latLngToVector3(from.lat, from.lng, radius);
  const toVec = latLngToVector3(to.lat, to.lng, radius);
  const points = [];

  for (let i = 0; i <= segments; i++) {
    const t = i / segments;
    const x = fromVec[0] * (1 - t) + toVec[0] * t;
    const y = fromVec[1] * (1 - t) + toVec[1] * t;
    const z = fromVec[2] * (1 - t) + toVec[2] * t;

    // Normalize and lift above surface
    const len = Math.sqrt(x * x + y * y + z * z);
    const elevation = 1 + 0.15 * Math.sin(Math.PI * t); // Arc height
    const scale = (radius * elevation) / len;

    points.push([x * scale, y * scale, z * scale]);
  }
  return points;
}

export const COUNTRY_POSITIONS = {
  US: { lat: 38.9, lng: -77.0, name: "United States" },
  CN: { lat: 39.9, lng: 116.4, name: "China" },
  DE: { lat: 52.5, lng: 13.4, name: "Germany" },
  JP: { lat: 35.7, lng: 139.7, name: "Japan" },
  GB: { lat: 51.5, lng: -0.1, name: "United Kingdom" },
  IN: { lat: 28.6, lng: 77.2, name: "India" },
  FR: { lat: 48.9, lng: 2.3, name: "France" },
  KR: { lat: 37.6, lng: 127.0, name: "South Korea" },
  BR: { lat: -15.8, lng: -47.9, name: "Brazil" },
  CA: { lat: 45.4, lng: -75.7, name: "Canada" },
  AU: { lat: -35.3, lng: 149.1, name: "Australia" },
  RU: { lat: 55.8, lng: 37.6, name: "Russia" },
  SA: { lat: 24.7, lng: 46.7, name: "Saudi Arabia" },
  SG: { lat: 1.3, lng: 103.8, name: "Singapore" },
  AE: { lat: 24.5, lng: 54.4, name: "UAE" },
  TW: { lat: 25.0, lng: 121.5, name: "Taiwan" },
  MX: { lat: 19.4, lng: -99.1, name: "Mexico" },
  NL: { lat: 52.4, lng: 4.9, name: "Netherlands" },
  TR: { lat: 39.9, lng: 32.9, name: "Turkey" },
  EG: { lat: 30.0, lng: 31.2, name: "Egypt" },
};
