import React, { useRef, useEffect } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls";
import { COUNTRY_POSITIONS, latLngToVector3, generateArcPoints } from "@/data/countries";
import { COASTLINES, MINOR_COASTLINES } from "@/data/coastlines";

const GLOBE_RADIUS = 2;
const ROUTE_COLORS = {
  air: "#00f3ff",
  sea: "#007aff",
  road: "#ffcc00",
};
const CATEGORY_COLORS = {
  oil: "#ff6b00",
  energy: "#ff3b30",
  semiconductors: "#00f3ff",
  grain: "#ffcc00",
  metals: "#007aff",
  vehicles: "#a855f7",
  pharma: "#34d399",
  tech: "#ec4899",
};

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
  const sceneRef = useRef(null);
  const cameraRef = useRef(null);
  const rendererRef = useRef(null);
  const markersRef = useRef({});
  const arcsGroupRef = useRef(null);
  const raycasterRef = useRef(new THREE.Raycaster());
  const mouseRef = useRef(new THREE.Vector2());
  const hoveredRef = useRef(null);
  const labelRef = useRef(null);
  const autoRotateRef = useRef(true);
  const frameRef = useRef(null);

  const propsRef = useRef({ onCountryClick, isStrikeMode, selectedCountry, struckCountry, affectedCountries, tradeRoutes, commodityFilter });
  useEffect(() => {
    propsRef.current = { onCountryClick, isStrikeMode, selectedCountry, struckCountry, affectedCountries, tradeRoutes, commodityFilter };
  });

  useEffect(() => {
    if (!containerRef.current) return;
    const container = containerRef.current;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#060608");
    sceneRef.current = scene;

    const camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 100);
    camera.position.set(0, 1, 5.5);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enablePan = false;
    controls.minDistance = 3;
    controls.maxDistance = 10;
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.rotateSpeed = 0.5;

    // Lights
    scene.add(new THREE.AmbientLight(0x334455, 0.3));
    const sunLight = new THREE.DirectionalLight(0xffffff, 0.4);
    sunLight.position.set(5, 3, 5);
    scene.add(sunLight);
    const cyanLight = new THREE.PointLight(0x00f3ff, 0.2, 20);
    cyanLight.position.set(-5, 2, -3);
    scene.add(cyanLight);

    // Stars - layered for depth
    for (let layer = 0; layer < 2; layer++) {
      const count = layer === 0 ? 4000 : 2000;
      const size = layer === 0 ? 0.1 : 0.2;
      const minR = layer === 0 ? 25 : 40;
      const starGeo = new THREE.BufferGeometry();
      const positions = new Float32Array(count * 3);
      for (let i = 0; i < count * 3; i += 3) {
        const r = minR + Math.random() * 40;
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        positions[i] = r * Math.sin(phi) * Math.cos(theta);
        positions[i + 1] = r * Math.sin(phi) * Math.sin(theta);
        positions[i + 2] = r * Math.cos(phi);
      }
      starGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({
        color: layer === 0 ? 0xaabbcc : 0xffffff,
        size, transparent: true, opacity: layer === 0 ? 0.4 : 0.7,
        sizeAttenuation: true,
      })));
    }

    // Globe sphere - dark with subtle color
    const globeGeo = new THREE.SphereGeometry(GLOBE_RADIUS, 96, 96);
    const globeMat = new THREE.MeshPhongMaterial({
      color: "#080c10",
      emissive: "#030508",
      specular: "#112233",
      shininess: 8,
      transparent: true,
      opacity: 0.97,
    });
    scene.add(new THREE.Mesh(globeGeo, globeMat));

    // Subtle grid lines
    const gridMat = new THREE.LineBasicMaterial({ color: "#0d1a1f", transparent: true, opacity: 0.5 });
    for (let lat = -60; lat <= 60; lat += 30) {
      const pts = [];
      for (let lng = 0; lng <= 360; lng += 3) {
        const v = latLngToVector3(lat, lng - 180, GLOBE_RADIUS + 0.001);
        pts.push(new THREE.Vector3(v[0], v[1], v[2]));
      }
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), gridMat));
    }
    for (let lng = -180; lng < 180; lng += 30) {
      const pts = [];
      for (let lat = -90; lat <= 90; lat += 3) {
        const v = latLngToVector3(lat, lng, GLOBE_RADIUS + 0.001);
        pts.push(new THREE.Vector3(v[0], v[1], v[2]));
      }
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), gridMat));
    }

    // CONTINENT COASTLINES - the key visual improvement
    const coastMat = new THREE.LineBasicMaterial({ color: "#1a3040", transparent: true, opacity: 0.7 });
    const coastGlowMat = new THREE.LineBasicMaterial({ color: "#0a3040", transparent: true, opacity: 0.35 });
    
    const drawCoastline = (coords, mat) => {
      if (!coords || coords.length < 2) return;
      const pts = coords.map(([lat, lng]) => {
        const v = latLngToVector3(lat, lng, GLOBE_RADIUS + 0.003);
        return new THREE.Vector3(v[0], v[1], v[2]);
      });
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat));
    };

    // Draw all coastlines
    Object.values(COASTLINES).forEach(coords => {
      drawCoastline(coords, coastMat);
      // Slightly larger glow version
      const glowPts = coords.map(([lat, lng]) => {
        const v = latLngToVector3(lat, lng, GLOBE_RADIUS + 0.006);
        return new THREE.Vector3(v[0], v[1], v[2]);
      });
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(glowPts), coastGlowMat));
    });
    MINOR_COASTLINES.forEach(coords => drawCoastline(coords, coastMat));

    // Atmosphere - double layer for richer glow
    const atmosVS = `varying vec3 vNormal; void main() { vNormal = normalize(normalMatrix * normal); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
    const atmosFS = `varying vec3 vNormal; void main() { float i = pow(0.6 - dot(vNormal, vec3(0,0,1.0)), 2.0); gl_FragColor = vec4(0.0, 0.85, 1.0, 1.0) * i * 0.5; }`;
    const atmosFS2 = `varying vec3 vNormal; void main() { float i = pow(0.55 - dot(vNormal, vec3(0,0,1.0)), 3.0); gl_FragColor = vec4(0.0, 0.4, 1.0, 1.0) * i * 0.3; }`;
    scene.add(new THREE.Mesh(
      new THREE.SphereGeometry(GLOBE_RADIUS * 1.08, 64, 64),
      new THREE.ShaderMaterial({ vertexShader: atmosVS, fragmentShader: atmosFS, blending: THREE.AdditiveBlending, side: THREE.BackSide, transparent: true })
    ));
    scene.add(new THREE.Mesh(
      new THREE.SphereGeometry(GLOBE_RADIUS * 1.15, 64, 64),
      new THREE.ShaderMaterial({ vertexShader: atmosVS, fragmentShader: atmosFS2, blending: THREE.AdditiveBlending, side: THREE.BackSide, transparent: true })
    ));

    // COUNTRY MARKERS - with labels and glow
    const markers = {};
    const createLabel = (text, color) => {
      const canvas = document.createElement("canvas");
      canvas.width = 160; canvas.height = 48;
      const ctx = canvas.getContext("2d");
      ctx.font = "bold 24px 'JetBrains Mono', Consolas, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.shadowColor = color;
      ctx.shadowBlur = 8;
      ctx.fillStyle = color;
      ctx.fillText(text, 80, 24);
      ctx.fillText(text, 80, 24); // double draw for brightness
      const texture = new THREE.CanvasTexture(canvas);
      const mat = new THREE.SpriteMaterial({ map: texture, transparent: true, opacity: 0.85, depthTest: false });
      const sprite = new THREE.Sprite(mat);
      sprite.scale.set(0.4, 0.12, 1);
      sprite.position.set(0, 0.14, 0);
      return sprite;
    };

    const createGlow = (color, size) => {
      const canvas = document.createElement("canvas");
      canvas.width = 64; canvas.height = 64;
      const ctx = canvas.getContext("2d");
      const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
      grad.addColorStop(0, color);
      grad.addColorStop(0.2, color + "aa");
      grad.addColorStop(0.5, color + "33");
      grad.addColorStop(1, "transparent");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, 64, 64);
      const texture = new THREE.CanvasTexture(canvas);
      const mat = new THREE.SpriteMaterial({ map: texture, transparent: true, opacity: 0.7, blending: THREE.AdditiveBlending, depthTest: false });
      const sprite = new THREE.Sprite(mat);
      sprite.scale.set(size, size, 1);
      return sprite;
    };

    Object.entries(COUNTRY_POSITIONS).forEach(([code, data]) => {
      const pos = latLngToVector3(data.lat, data.lng, GLOBE_RADIUS + 0.018);
      const group = new THREE.Group();
      group.position.set(pos[0], pos[1], pos[2]);
      group.userData = { code, name: data.name };

      // Hitbox
      const hitbox = new THREE.Mesh(
        new THREE.SphereGeometry(0.16, 12, 12),
        new THREE.MeshBasicMaterial({ visible: false })
      );
      hitbox.userData = { code, name: data.name, isHitbox: true };
      group.add(hitbox);

      // Glow
      const glow = createGlow("#00f3ff", 0.3);
      group.add(glow);

      // Dot
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.05, 16, 16),
        new THREE.MeshBasicMaterial({ color: "#00f3ff" })
      );
      group.add(dot);

      // Ring
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.065, 0.08, 32),
        new THREE.MeshBasicMaterial({ color: "#00f3ff", transparent: true, opacity: 0.6, side: THREE.DoubleSide })
      );
      group.add(ring);

      // Label
      const label = createLabel(code, "#00f3ff");
      group.add(label);

      scene.add(group);
      markers[code] = { group, dot, ring, hitbox, glow, label };
    });
    markersRef.current = markers;

    // Arcs group
    const arcsGroup = new THREE.Group();
    scene.add(arcsGroup);
    arcsGroupRef.current = arcsGroup;

    // Bottleneck markers
    bottlenecks.forEach(bn => {
      const pos = latLngToVector3(bn.lat, bn.lng, GLOBE_RADIUS + 0.015);
      const group = new THREE.Group();
      group.position.set(pos[0], pos[1], pos[2]);
      
      const diamond = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.05, 0),
        new THREE.MeshBasicMaterial({ color: "#ff3b30", transparent: true, opacity: 0.9 })
      );
      group.add(diamond);

      const bnGlow = createGlow("#ff3b30", 0.2);
      group.add(bnGlow);

      group.userData = { type: "bottleneck", name: bn.name, risk: bn.risk_score, trade: bn.daily_trade_value };
      scene.add(group);
    });

    // Tooltip label
    const tooltipEl = document.createElement("div");
    tooltipEl.style.cssText = "position:absolute;padding:6px 12px;font-size:12px;font-family:'JetBrains Mono',monospace;color:#00f3ff;pointer-events:none;display:none;z-index:10;white-space:nowrap;background:rgba(0,0,0,0.7);border:1px solid rgba(0,243,255,0.3);backdrop-filter:blur(8px);";
    container.appendChild(tooltipEl);
    labelRef.current = tooltipEl;

    // Events
    const onMouseMove = (e) => {
      const rect = container.getBoundingClientRect();
      mouseRef.current.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      mouseRef.current.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    };
    const onClick = (e) => {
      const rect = container.getBoundingClientRect();
      const mouse = new THREE.Vector2(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1
      );
      raycasterRef.current.setFromCamera(mouse, camera);
      const hitboxes = Object.values(markersRef.current).map(m => m.hitbox);
      const intersects = raycasterRef.current.intersectObjects(hitboxes);
      if (intersects.length > 0) {
        const code = intersects[0].object.parent.userData.code;
        autoRotateRef.current = false;
        if (propsRef.current.onCountryClick) propsRef.current.onCountryClick(code);
      } else {
        autoRotateRef.current = true;
      }
    };
    container.addEventListener("mousemove", onMouseMove);
    container.addEventListener("click", onClick);

    // Animation loop
    const clock = new THREE.Clock();
    const animate = () => {
      frameRef.current = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();
      controls.update();

      if (autoRotateRef.current) {
        camera.position.applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.0006);
        camera.lookAt(0, 0, 0);
      }

      // Hover
      raycasterRef.current.setFromCamera(mouseRef.current, camera);
      const hitboxes = Object.values(markersRef.current).map(m => m.hitbox);
      const intersects = raycasterRef.current.intersectObjects(hitboxes);
      if (intersects.length > 0) {
        const obj = intersects[0].object;
        const code = obj.parent.userData.code;
        const name = obj.parent.userData.name;
        if (hoveredRef.current !== code) {
          hoveredRef.current = code;
          container.style.cursor = "pointer";
          tooltipEl.textContent = `${name} (${code})`;
          tooltipEl.style.display = "block";
        }
        const vector = obj.parent.position.clone().project(camera);
        const x = (vector.x * 0.5 + 0.5) * container.clientWidth;
        const y = (-vector.y * 0.5 + 0.5) * container.clientHeight;
        tooltipEl.style.left = `${x + 18}px`;
        tooltipEl.style.top = `${y - 12}px`;
      } else {
        if (hoveredRef.current) {
          hoveredRef.current = null;
          container.style.cursor = propsRef.current.isStrikeMode ? "crosshair" : "default";
          tooltipEl.style.display = "none";
        }
      }

      // Animate markers
      Object.entries(markersRef.current).forEach(([code, m]) => {
        const { selectedCountry: sc, struckCountry: stc, affectedCountries: ac } = propsRef.current;
        const isSelected = sc === code;
        const isStruck = stc === code || (ac && ac.includes(code));
        const isHovered = hoveredRef.current === code;

        const color = isStruck ? "#ff3b30" : isSelected ? "#00f3ff" : "#00f3ff";
        m.dot.material.color.set(color);
        m.ring.material.color.set(color);
        
        const scale = isHovered ? 1.6 : isSelected ? 1.4 : 1;
        m.dot.scale.setScalar(scale);
        m.ring.rotation.z += 0.01;
        
        // Glow pulse
        const glowScale = isHovered ? 0.5 : isSelected ? 0.45 : 0.3 + Math.sin(elapsed * 1.5 + code.charCodeAt(0)) * 0.05;
        m.glow.scale.set(glowScale, glowScale, 1);
        
        if (isStruck) {
          m.glow.material.color.set("#ff3b30");
          const pulse = Math.sin(elapsed * 3) * 0.3 + 1;
          m.ring.scale.set(pulse, pulse, pulse);
          m.glow.scale.set(0.5 * pulse, 0.5 * pulse, 1);
        } else {
          m.glow.material.color.set("#00f3ff");
          m.ring.scale.set(1, 1, 1);
        }
      });

      // Animate bottlenecks
      scene.children.forEach(child => {
        if (child.userData?.type === "bottleneck") {
          const pulse = Math.sin(elapsed * 2) * 0.25 + 1;
          child.children[0].scale.set(pulse, pulse, pulse);
        }
      });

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
      container.removeEventListener("click", onClick);
      if (tooltipEl.parentNode) tooltipEl.parentNode.removeChild(tooltipEl);
      if (renderer.domElement?.parentNode) renderer.domElement.parentNode.removeChild(renderer.domElement);
      renderer.dispose();
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Update arcs
  useEffect(() => {
    if (!arcsGroupRef.current) return;
    const group = arcsGroupRef.current;
    while (group.children.length > 0) {
      const c = group.children[0];
      if (c.geometry) c.geometry.dispose();
      if (c.material) c.material.dispose();
      group.remove(c);
    }

    let routes = tradeRoutes;
    if (commodityFilter && commodityFilter !== "all") {
      routes = routes.filter(r => r.category === commodityFilter);
    }

    routes.forEach(route => {
      const fromPos = COUNTRY_POSITIONS[route.from];
      const toPos = COUNTRY_POSITIONS[route.to];
      if (!fromPos || !toPos) return;

      const arcPoints = generateArcPoints(fromPos, toPos, GLOBE_RADIUS);
      const points = arcPoints.map(p => new THREE.Vector3(p[0], p[1], p[2]));
      const geo = new THREE.BufferGeometry().setFromPoints(points);
      
      // Use category color or route type color
      const color = CATEGORY_COLORS[route.category] || ROUTE_COLORS[route.type] || "#007aff";
      const isHighlighted = selectedCountry === route.from || selectedCountry === route.to ||
                            struckCountry === route.from || struckCountry === route.to;
      
      const mat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: isHighlighted ? 0.9 : 0.35,
      });
      group.add(new THREE.Line(geo, mat));

      // Add a brighter glow line for highlighted routes
      if (isHighlighted) {
        const glowMat = new THREE.LineBasicMaterial({
          color,
          transparent: true,
          opacity: 0.3,
        });
        const glowPts = arcPoints.map(p => {
          const len = Math.sqrt(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
          const s = (len + 0.01) / len;
          return new THREE.Vector3(p[0]*s, p[1]*s, p[2]*s);
        });
        group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(glowPts), glowMat));
      }
    });
  }, [tradeRoutes, commodityFilter, selectedCountry, struckCountry]);

  // Update marker colors
  useEffect(() => {
    Object.entries(markersRef.current).forEach(([code, m]) => {
      const isSelected = selectedCountry === code;
      const isStruck = struckCountry === code || affectedCountries.includes(code);
      const color = isStruck ? "#ff3b30" : isSelected ? "#00f3ff" : "#00f3ff";
      m.dot.material.color.set(color);
      m.ring.material.color.set(color);
      if (m.label?.material?.map) {
        // Recreate label with new color if struck
        if (isStruck) {
          m.label.material.opacity = 1;
        } else {
          m.label.material.opacity = 0.85;
        }
      }
    });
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
