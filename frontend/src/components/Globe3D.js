import React, { useRef, useEffect } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls";
import ThreeGlobe from "three-globe";
import * as topojson from "topojson-client";
import { COUNTRY_POSITIONS, latLngToVector3, generateArcPoints } from "@/data/countries";

// Unique color for each country - vibrant Neon-Noir palette
const COUNTRY_COLORS = {
  US: "#1b3a6b", CN: "#6b1b2e", DE: "#2a5c3a", JP: "#5c2a6b", GB: "#1b4a6b",
  IN: "#6b4a1b", FR: "#2a3a6b", KR: "#4a2a6b", BR: "#3a6b1b", CA: "#2a4a5c",
  AU: "#6b3a1b", RU: "#1b3a5c", SA: "#6b5c1b", SG: "#1b5c5c", AE: "#5c4a1b",
  TW: "#3a1b6b", MX: "#5c3a1b", NL: "#1b4a5c", TR: "#6b2a2a", EG: "#6b5a2a",
  IT: "#2a6b4a", ES: "#6b2a4a", PL: "#3a3a6b", SE: "#1b5c6b", NO: "#2a6b6b",
  CH: "#4a5c3a", ID: "#5c2a3a", TH: "#2a5c4a", VN: "#4a1b3a", MY: "#2a5c3a",
  PH: "#4a2a4a", ZA: "#3a1b5c", NG: "#5c4a2a", KE: "#2a5c2a", AR: "#4a6b2a",
  CL: "#1b3a5c", CO: "#5c2a5c", PE: "#2a5c5c", IL: "#5c5c2a", QA: "#6b4a3a",
  PK: "#4a2a6b", BD: "#6b4a2a", NZ: "#1b6b4a", UA: "#3a5c5c", IR: "#6b3a1b",
  IQ: "#5c2a1b",
};

// Fallback colors for countries not in our list - by region
const REGION_COLORS = {
  "Africa": "#2a2a1b",
  "Americas": "#1b2a2a",
  "Asia": "#2a1b2a",
  "Europe": "#1b2530",
  "Oceania": "#2a2a24",
};

// ISO Alpha-2 to Alpha-3 mapping for matching
const ISO2_TO_3 = {
  US: "USA", CN: "CHN", DE: "DEU", JP: "JPN", GB: "GBR", IN: "IND", FR: "FRA",
  KR: "KOR", BR: "BRA", CA: "CAN", AU: "AUS", RU: "RUS", SA: "SAU", SG: "SGP",
  AE: "ARE", TW: "TWN", MX: "MEX", NL: "NLD", TR: "TUR", EG: "EGY", IT: "ITA",
  ES: "ESP", PL: "POL", SE: "SWE", NO: "NOR", CH: "CHE", ID: "IDN", TH: "THA",
  VN: "VNM", MY: "MYS", PH: "PHL", ZA: "ZAF", NG: "NGA", KE: "KEN", AR: "ARG",
  CL: "CHL", CO: "COL", PE: "PER", IL: "ISR", QA: "QAT", PK: "PAK", BD: "BGD",
  NZ: "NZL", UA: "UKR", IR: "IRN", IQ: "IRQ",
};

const ISO3_TO_2 = Object.fromEntries(Object.entries(ISO2_TO_3).map(([k, v]) => [v, k]));

const CATEGORY_COLORS = {
  oil: "#ff6b00", energy: "#ff3b30", semiconductors: "#00f3ff", grain: "#ffcc00",
  metals: "#007aff", vehicles: "#a855f7", pharma: "#34d399", tech: "#ec4899",
};
const ROUTE_TYPE_COLORS = { air: "#00f3ff", sea: "#007aff", road: "#ffcc00" };

export default function Globe3D({
  tradeRoutes = [],
  selectedCountry,
  struckCountry,
  isStrikeMode,
  commodityFilter,
  bottlenecks = [],
  countryVolatility = {},
  onCountryClick,
  affectedCountries = [],
}) {
  const containerRef = useRef(null);
  const globeObjRef = useRef(null);
  const rendererRef = useRef(null);
  const frameRef = useRef(null);
  const autoRotateRef = useRef(true);
  const countryFeaturesRef = useRef(null);

  const propsRef = useRef({ onCountryClick, isStrikeMode, selectedCountry, struckCountry, affectedCountries, tradeRoutes, commodityFilter });
  useEffect(() => {
    propsRef.current = { onCountryClick, isStrikeMode, selectedCountry, struckCountry, affectedCountries, tradeRoutes, commodityFilter };
  });

  // Initial setup
  useEffect(() => {
    if (!containerRef.current) return;
    const container = containerRef.current;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#050508");

    const camera = new THREE.PerspectiveCamera(50, container.clientWidth / container.clientHeight, 0.1, 1000);
    camera.position.set(0, 0, 300);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enablePan = false;
    controls.minDistance = 150;
    controls.maxDistance = 500;
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.rotateSpeed = 0.5;

    // Lights
    scene.add(new THREE.AmbientLight(0x334455, 1.0));
    const dLight = new THREE.DirectionalLight(0xffffff, 0.6);
    dLight.position.set(200, 100, 200);
    scene.add(dLight);
    const dLight2 = new THREE.DirectionalLight(0x005566, 0.3);
    dLight2.position.set(-200, -100, -200);
    scene.add(dLight2);

    // Stars
    const starGeo = new THREE.BufferGeometry();
    const starPos = new Float32Array(8000 * 3);
    for (let i = 0; i < 8000 * 3; i += 3) {
      const r = 500 + Math.random() * 500;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      starPos[i] = r * Math.sin(phi) * Math.cos(theta);
      starPos[i + 1] = r * Math.sin(phi) * Math.sin(theta);
      starPos[i + 2] = r * Math.cos(phi);
    }
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
    scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xaaccee, size: 0.8, transparent: true, opacity: 0.5 })));

    // Create Three Globe
    const globe = new ThreeGlobe({ animateIn: false })
      .showGlobe(true)
      .showAtmosphere(true)
      .atmosphereColor("#006088")
      .atmosphereAltitude(0.2)
      .globeMaterial(new THREE.MeshPhongMaterial({
        color: "#080a0f",
        emissive: "#030508",
        specular: "#112233",
        shininess: 10,
      }));

    scene.add(globe);
    globeObjRef.current = globe;

    // Fetch world GeoJSON data
    fetch("https://cdn.jsdelivr.net/npm/world-atlas@2/countries-110m.json")
      .then(res => res.json())
      .then(worldData => {
        const countries = topojson.feature(worldData, worldData.objects.countries);

        // Map numeric IDs to ISO codes using Natural Earth convention
        const numericToIso3 = {};
        // Standard ISO 3166-1 numeric codes
        const numMap = {
          "4": "AFG", "8": "ALB", "12": "DZA", "24": "AGO", "32": "ARG", "36": "AUS",
          "40": "AUT", "48": "BHR", "50": "BGD", "56": "BEL", "68": "BOL", "76": "BRA",
          "100": "BGR", "104": "MMR", "116": "KHM", "120": "CMR", "124": "CAN", "144": "LKA",
          "148": "TCD", "152": "CHL", "156": "CHN", "158": "TWN", "170": "COL", "178": "COG",
          "180": "COD", "188": "CRI", "191": "HRV", "192": "CUB", "196": "CYP", "203": "CZE",
          "208": "DNK", "218": "ECU", "818": "EGY", "222": "SLV", "231": "ETH", "232": "ERI",
          "233": "EST", "246": "FIN", "250": "FRA", "266": "GAB", "268": "GEO", "276": "DEU",
          "288": "GHA", "300": "GRC", "320": "GTM", "324": "GIN", "328": "GUY", "332": "HTI",
          "340": "HND", "348": "HUN", "352": "ISL", "356": "IND", "360": "IDN", "364": "IRN",
          "368": "IRQ", "372": "IRL", "376": "ISR", "380": "ITA", "384": "CIV", "388": "JAM",
          "392": "JPN", "398": "KAZ", "400": "JOR", "404": "KEN", "408": "PRK", "410": "KOR",
          "414": "KWT", "417": "KGZ", "418": "LAO", "422": "LBN", "426": "LSO", "428": "LVA",
          "430": "LBR", "434": "LBY", "440": "LTU", "442": "LUX", "450": "MDG", "454": "MWI",
          "458": "MYS", "466": "MLI", "478": "MRT", "484": "MEX", "496": "MNG", "498": "MDA",
          "504": "MAR", "508": "MOZ", "512": "OMN", "516": "NAM", "524": "NPL", "528": "NLD",
          "540": "NCL", "548": "VUT", "554": "NZL", "558": "NIC", "562": "NER", "566": "NGA",
          "578": "NOR", "586": "PAK", "591": "PAN", "598": "PNG", "600": "PRY", "604": "PER",
          "608": "PHL", "616": "POL", "620": "PRT", "630": "PRI", "634": "QAT", "642": "ROU",
          "643": "RUS", "646": "RWA", "682": "SAU", "686": "SEN", "688": "SRB", "694": "SLE",
          "702": "SGP", "703": "SVK", "704": "VNM", "705": "SVN", "706": "SOM", "710": "ZAF",
          "716": "ZWE", "724": "ESP", "728": "SSD", "729": "SDN", "740": "SUR", "748": "SWZ",
          "752": "SWE", "756": "CHE", "760": "SYR", "762": "TJK", "764": "THA", "768": "TGO",
          "780": "TTO", "784": "ARE", "788": "TUN", "792": "TUR", "795": "TKM", "800": "UGA",
          "804": "UKR", "807": "MKD", "826": "GBR", "834": "TZA", "840": "USA", "854": "BFA",
          "858": "URY", "860": "UZB", "862": "VEN", "887": "YEM", "894": "ZMB",
          "10": "ATA", "-99": "XXX", "275": "PSE", "732": "ESH",
        };
        Object.entries(numMap).forEach(([num, iso3]) => { numericToIso3[num] = iso3; });

        // Color each country
        const getCountryColor = (feature) => {
          const id = feature.id || feature.properties?.["ISO_A3"];
          const iso3 = numericToIso3[id] || id;
          const iso2 = ISO3_TO_2[iso3];

          const { selectedCountry: sc, struckCountry: stc, affectedCountries: ac } = propsRef.current;

          if (iso2 && stc === iso2) return "#551111";
          if (iso2 && ac && ac.includes(iso2)) return "#331111";
          if (iso2 && sc === iso2) return "#0a2a35";

          if (iso2 && COUNTRY_COLORS[iso2]) return COUNTRY_COLORS[iso2];

          // Assign a consistent color based on ID hash
          const hash = (id || "0").split("").reduce((a, c) => a + c.charCodeAt(0), 0);
          const hue = (hash * 137) % 360;
          const r = Math.floor(25 + 40 * Math.abs(Math.sin(hue * 0.017)));
          const g = Math.floor(25 + 40 * Math.abs(Math.sin(hue * 0.017 + 2)));
          const b = Math.floor(25 + 40 * Math.abs(Math.sin(hue * 0.017 + 4)));
          return `rgb(${r},${g},${b})`;
        };

        // Set polygon properties separately to avoid chain breakage
        globe.polygonCapColor(feat => getCountryColor(feat));
        globe.polygonSideColor(() => "rgba(0, 40, 55, 0.8)");
        globe.polygonStrokeColor(() => "#0d4a5a");
        globe.polygonAltitude(feat => {
            const id = feat.id || "";
            const iso3 = numericToIso3[id] || id;
            const iso2 = ISO3_TO_2[iso3];
            const { selectedCountry: sc, struckCountry: stc } = propsRef.current;
            if (iso2 && (sc === iso2 || stc === iso2)) return 0.02;
            return 0.006;
        });
        globe.polygonsData(countries.features);

        // Store features + mapping for raycasting
        countryFeaturesRef.current = { features: countries.features, numericToIso3 };
      })
      .catch(err => console.error("Failed to load world data:", err));

    // Tooltip
    const tooltipEl = document.createElement("div");
    tooltipEl.style.cssText = "position:absolute;padding:6px 12px;font-size:12px;font-family:'JetBrains Mono',monospace;color:#00f3ff;pointer-events:none;display:none;z-index:10;white-space:nowrap;background:rgba(0,0,0,0.8);border:1px solid rgba(0,243,255,0.3);backdrop-filter:blur(8px);";
    container.appendChild(tooltipEl);

    // Raycaster for click/hover on polygons
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();
    const GLOBE_RADIUS = 100; // three-globe default

    // Convert 3D intersection point to lat/lng, accounting for globe rotation
    const pointToGeo = (point) => {
      // Ensure world matrix is up-to-date before converting
      globe.updateMatrixWorld(true);
      const local = point.clone();
      globe.worldToLocal(local);
      const r = local.length();
      const lat = Math.asin(Math.max(-1, Math.min(1, local.y / r))) * (180 / Math.PI);
      const lng = Math.atan2(local.x, local.z) * (180 / Math.PI);
      return { lat, lng };
    };

    // Find nearest country from geo coords using haversine-like distance
    const findNearestCountry = (lat, lng) => {
      let bestCode = null;
      let bestDist = Infinity;
      for (const [code, data] of Object.entries(COUNTRY_POSITIONS)) {
        const dLat = lat - data.lat;
        const dLng = lng - data.lng;
        // Simple angular distance (approximate, sufficient for nearest-neighbor)
        const dist = dLat * dLat + dLng * dLng * Math.cos(lat * Math.PI / 180) * Math.cos(lat * Math.PI / 180);
        if (dist < bestDist) {
          bestDist = dist;
          bestCode = code;
        }
      }
      // Threshold: if nearest country is > 20 degrees away, likely ocean
      return bestDist < 400 ? bestCode : null;
    };

    const doRaycast = (e) => {
      const rect = container.getBoundingClientRect();
      mouse.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(mouse, camera);
      // Ensure matrices are current for accurate intersection
      globe.updateMatrixWorld(true);
      return raycaster.intersectObjects(globe.children, true);
    };

    const getCountryFromClick = (e) => {
      const intersects = doRaycast(e);
      if (intersects.length === 0) return null;
      // Use only the FIRST (closest) intersection — always the near side of the globe
      const hit = intersects[0];
      const geo = pointToGeo(hit.point);
      return findNearestCountry(geo.lat, geo.lng);
    };

    // Click handler
    let mouseDownPos = null;
    const onMouseDown = (e) => { mouseDownPos = { x: e.clientX, y: e.clientY }; };
    const onClick = (e) => {
      if (mouseDownPos && (Math.abs(e.clientX - mouseDownPos.x) > 5 || Math.abs(e.clientY - mouseDownPos.y) > 5)) return;
      const countryCode = getCountryFromClick(e);
      if (countryCode && propsRef.current.onCountryClick) {
        autoRotateRef.current = false;
        propsRef.current.onCountryClick(countryCode);
      }
    };

    // Hover handler
    const onHover = (e) => {
      const countryCode = getCountryFromClick(e);
      if (countryCode) {
        container.style.cursor = "pointer";
        const name = COUNTRY_POSITIONS[countryCode]?.name || countryCode;
        if (tooltipEl) {
          tooltipEl.textContent = `${name} (${countryCode})`;
          tooltipEl.style.display = "block";
        }
      } else {
        container.style.cursor = propsRef.current.isStrikeMode ? "crosshair" : "default";
        if (tooltipEl) tooltipEl.style.display = "none";
      }
    };

    renderer.domElement.addEventListener("mousedown", onMouseDown);
    renderer.domElement.addEventListener("click", onClick);
    renderer.domElement.addEventListener("mousemove", onHover);

    // Labels for key countries
    const labelData = Object.entries(COUNTRY_POSITIONS)
      .filter(([code]) => Object.keys(COUNTRY_COLORS).includes(code))
      .map(([code, data]) => ({
        lat: data.lat,
        lng: data.lng,
        text: code,
        size: 0.7,
        color: "#00e0f0",
      }));

    globe
      .labelsData(labelData)
      .labelText("text")
      .labelSize("size")
      .labelColor("color")
      .labelDotRadius(0.4)
      .labelDotOrientation(() => "bottom")
      .labelAltitude(0.01)
      .labelResolution(3);

    // Bottleneck points
    const bnData = bottlenecks.map(bn => ({
      lat: bn.lat,
      lng: bn.lng,
      size: 0.6,
      color: "#ff3b30",
      name: bn.name,
    }));
    globe
      .pointsData(bnData)
      .pointLat("lat")
      .pointLng("lng")
      .pointColor("color")
      .pointAltitude(0.02)
      .pointRadius("size");

    // Track mouse for tooltip position
    const onMouseMove = (e) => {
      if (tooltipEl && tooltipEl.style.display === "block") {
        tooltipEl.style.left = `${e.clientX + 15}px`;
        tooltipEl.style.top = `${e.clientY - 10}px`;
      }
    };
    container.addEventListener("mousemove", onMouseMove);

    // Animation
    const animate = () => {
      frameRef.current = requestAnimationFrame(animate);
      controls.update();
      if (autoRotateRef.current) {
        globe.rotation.y += 0.001;
      }
      renderer.render(scene, camera);
    };
    animate();

    const onResize = () => {
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    };
    window.addEventListener("resize", onResize);

    return () => {
      cancelAnimationFrame(frameRef.current);
      window.removeEventListener("resize", onResize);
      container.removeEventListener("mousemove", onMouseMove);
      renderer.domElement.removeEventListener("mousedown", onMouseDown);
      renderer.domElement.removeEventListener("click", onClick);
      renderer.domElement.removeEventListener("mousemove", onHover);
      if (tooltipEl?.parentNode) tooltipEl.parentNode.removeChild(tooltipEl);
      if (renderer.domElement?.parentNode) renderer.domElement.parentNode.removeChild(renderer.domElement);
      renderer.dispose();
    };
  }, []); // eslint-disable-line

  // Update arcs when routes change
  useEffect(() => {
    if (!globeObjRef.current) return;
    const globe = globeObjRef.current;

    let routes = tradeRoutes;
    if (commodityFilter && commodityFilter !== "all") {
      routes = routes.filter(r => r.category === commodityFilter);
    }

    const arcData = routes
      .filter(r => COUNTRY_POSITIONS[r.from] && COUNTRY_POSITIONS[r.to])
      .map(r => ({
        startLat: COUNTRY_POSITIONS[r.from].lat,
        startLng: COUNTRY_POSITIONS[r.from].lng,
        endLat: COUNTRY_POSITIONS[r.to].lat,
        endLng: COUNTRY_POSITIONS[r.to].lng,
        color: CATEGORY_COLORS[r.category] || ROUTE_TYPE_COLORS[r.type] || "#007aff",
        isHighlighted: selectedCountry === r.from || selectedCountry === r.to ||
                       struckCountry === r.from || struckCountry === r.to,
        stroke: r.type === "air" ? 0.4 : r.type === "sea" ? 0.3 : 0.25,
      }));

    globe
      .arcsData(arcData)
      .arcStartLat("startLat")
      .arcStartLng("startLng")
      .arcEndLat("endLat")
      .arcEndLng("endLng")
      .arcColor(d => {
        if (d.isHighlighted) return d.color;
        // Dim the color by mixing with dark instead of alpha hex
        const c = parseInt(d.color.slice(1), 16);
        const r = Math.floor(((c >> 16) & 255) * 0.3);
        const g = Math.floor(((c >> 8) & 255) * 0.3);
        const b = Math.floor((c & 255) * 0.3);
        return `rgb(${r},${g},${b})`;
      })
      .arcStroke(d => d.isHighlighted ? 0.8 : d.stroke)
      .arcAltitudeAutoScale(0.3)
      .arcDashLength(0.5)
      .arcDashGap(0.2)
      .arcDashAnimateTime(2000);

  }, [tradeRoutes, commodityFilter, selectedCountry, struckCountry]);

  // Update polygon colors when selection changes
  useEffect(() => {
    if (!globeObjRef.current) return;
    // Force polygon re-render by resetting the data
    const globe = globeObjRef.current;
    const currentData = globe.polygonsData();
    if (currentData && currentData.length > 0) {
      globe.polygonsData([...currentData]);
    }
  }, [selectedCountry, struckCountry, affectedCountries]);

  useEffect(() => {
    if (containerRef.current) {
      containerRef.current.style.cursor = isStrikeMode ? "crosshair" : "default";
    }
  }, [isStrikeMode]);

  return (
    <div
      ref={containerRef}
      className="globe-container"
      data-testid="globe-container"
      style={{ position: "fixed", inset: 0, zIndex: 0 }}
    />
  );
}
