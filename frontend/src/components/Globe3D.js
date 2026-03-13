import React, { useRef, useEffect, useCallback } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls";
import { COUNTRY_POSITIONS, latLngToVector3, generateArcPoints } from "@/data/countries";

const GLOBE_RADIUS = 2;
const ROUTE_COLORS = { air: "#00f3ff", sea: "#007aff", road: "#ffcc00" };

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
  const controlsRef = useRef(null);
  const markersRef = useRef({});
  const arcsGroupRef = useRef(null);
  const raycasterRef = useRef(new THREE.Raycaster());
  const mouseRef = useRef(new THREE.Vector2());
  const hoveredRef = useRef(null);
  const labelRef = useRef(null);
  const autoRotateRef = useRef(true);
  const frameRef = useRef(null);

  // Store latest props in refs for event handlers
  const propsRef = useRef({ onCountryClick, isStrikeMode, selectedCountry, struckCountry, affectedCountries, tradeRoutes, commodityFilter });
  useEffect(() => {
    propsRef.current = { onCountryClick, isStrikeMode, selectedCountry, struckCountry, affectedCountries, tradeRoutes, commodityFilter };
  });

  // Initialize scene
  useEffect(() => {
    if (!containerRef.current) return;
    const container = containerRef.current;

    // Scene
    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#0a0a0a");
    sceneRef.current = scene;

    // Camera
    const camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 100);
    camera.position.set(0, 0, 5.5);
    cameraRef.current = camera;

    // Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // Controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enablePan = false;
    controls.minDistance = 3;
    controls.maxDistance = 10;
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.rotateSpeed = 0.5;
    controlsRef.current = controls;

    // Lights
    scene.add(new THREE.AmbientLight(0xffffff, 0.15));
    const pointLight = new THREE.PointLight(0xffffff, 0.3);
    pointLight.position.set(10, 10, 10);
    scene.add(pointLight);
    const blueLight = new THREE.PointLight(0x007aff, 0.1);
    blueLight.position.set(-10, -5, -10);
    scene.add(blueLight);

    // Stars
    const starGeo = new THREE.BufferGeometry();
    const starPositions = new Float32Array(6000);
    for (let i = 0; i < 6000; i += 3) {
      const r = 30 + Math.random() * 40;
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      starPositions[i] = r * Math.sin(phi) * Math.cos(theta);
      starPositions[i + 1] = r * Math.sin(phi) * Math.sin(theta);
      starPositions[i + 2] = r * Math.cos(phi);
    }
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPositions, 3));
    scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xffffff, size: 0.12, transparent: true, opacity: 0.5, sizeAttenuation: true })));

    // Globe sphere
    const globeGeo = new THREE.SphereGeometry(GLOBE_RADIUS, 64, 64);
    const globeMat = new THREE.MeshPhongMaterial({ color: "#050505", emissive: "#020808", specular: "#111111", shininess: 5, transparent: true, opacity: 0.95 });
    scene.add(new THREE.Mesh(globeGeo, globeMat));

    // Grid lines
    const gridMat = new THREE.LineBasicMaterial({ color: "#1a2a2a", transparent: true, opacity: 0.3 });
    for (let lat = -60; lat <= 60; lat += 30) {
      const pts = [];
      for (let lng = 0; lng <= 360; lng += 5) {
        const v = latLngToVector3(lat, lng - 180, GLOBE_RADIUS + 0.002);
        pts.push(new THREE.Vector3(v[0], v[1], v[2]));
      }
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), gridMat));
    }
    for (let lng = -180; lng < 180; lng += 30) {
      const pts = [];
      for (let lat = -90; lat <= 90; lat += 5) {
        const v = latLngToVector3(lat, lng, GLOBE_RADIUS + 0.002);
        pts.push(new THREE.Vector3(v[0], v[1], v[2]));
      }
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), gridMat));
    }

    // Atmosphere glow
    const atmosVS = `varying vec3 vNormal; void main() { vNormal = normalize(normalMatrix * normal); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
    const atmosFS = `varying vec3 vNormal; void main() { float intensity = pow(0.65 - dot(vNormal, vec3(0,0,1.0)), 2.0); gl_FragColor = vec4(0.0, 0.95, 1.0, 1.0) * intensity * 0.4; }`;
    const atmosMesh = new THREE.Mesh(
      new THREE.SphereGeometry(GLOBE_RADIUS * 1.12, 64, 64),
      new THREE.ShaderMaterial({ vertexShader: atmosVS, fragmentShader: atmosFS, blending: THREE.AdditiveBlending, side: THREE.BackSide, transparent: true })
    );
    scene.add(atmosMesh);

    // Country markers
    const markers = {};
    Object.entries(COUNTRY_POSITIONS).forEach(([code, data]) => {
      const pos = latLngToVector3(data.lat, data.lng, GLOBE_RADIUS + 0.01);
      const group = new THREE.Group();
      group.position.set(pos[0], pos[1], pos[2]);
      group.userData = { code, name: data.name };

      // Invisible hitbox sphere (larger for easier clicking)
      const hitbox = new THREE.Mesh(
        new THREE.SphereGeometry(0.12, 16, 16),
        new THREE.MeshBasicMaterial({ visible: false })
      );
      hitbox.userData = { code, name: data.name, isHitbox: true };
      group.add(hitbox);

      // Visible dot
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.04, 16, 16),
        new THREE.MeshBasicMaterial({ color: "#00f3ff" })
      );
      group.add(dot);

      // Ring
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.055, 0.07, 32),
        new THREE.MeshBasicMaterial({ color: "#00f3ff", transparent: true, opacity: 0.5, side: THREE.DoubleSide })
      );
      group.add(ring);

      scene.add(group);
      markers[code] = { group, dot, ring, hitbox };
    });
    markersRef.current = markers;

    // Arcs group
    const arcsGroup = new THREE.Group();
    scene.add(arcsGroup);
    arcsGroupRef.current = arcsGroup;

    // Bottleneck markers
    bottlenecks.forEach(bn => {
      const pos = latLngToVector3(bn.lat, bn.lng, GLOBE_RADIUS + 0.01);
      const mesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.04, 0),
        new THREE.MeshBasicMaterial({ color: "#ff3b30", transparent: true, opacity: 0.8 })
      );
      mesh.position.set(pos[0], pos[1], pos[2]);
      mesh.userData = { type: "bottleneck", name: bn.name, risk: bn.risk_score, trade: bn.daily_trade_value };
      scene.add(mesh);
    });

    // Label div
    const label = document.createElement("div");
    label.className = "glass-panel";
    label.style.cssText = "position:absolute;padding:4px 8px;font-size:11px;font-family:'JetBrains Mono',monospace;color:#00f3ff;pointer-events:none;display:none;z-index:10;white-space:nowrap;";
    container.appendChild(label);
    labelRef.current = label;

    // Mouse events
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

    // Animation
    const clock = new THREE.Clock();
    const animate = () => {
      frameRef.current = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();

      controls.update();

      // Auto rotate
      if (autoRotateRef.current) {
        camera.position.applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.0008);
        camera.lookAt(0, 0, 0);
      }

      // Hover detection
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
          if (labelRef.current) {
            labelRef.current.textContent = `${name} (${code})`;
            labelRef.current.style.display = "block";
          }
        }
        // Update label position
        const vector = obj.parent.position.clone().project(camera);
        const x = (vector.x * 0.5 + 0.5) * container.clientWidth;
        const y = (-vector.y * 0.5 + 0.5) * container.clientHeight;
        if (labelRef.current) {
          labelRef.current.style.left = `${x + 15}px`;
          labelRef.current.style.top = `${y - 10}px`;
        }
      } else {
        if (hoveredRef.current) {
          hoveredRef.current = null;
          container.style.cursor = propsRef.current.isStrikeMode ? "crosshair" : "default";
          if (labelRef.current) labelRef.current.style.display = "none";
        }
      }

      // Animate markers
      Object.entries(markersRef.current).forEach(([code, m]) => {
        const { isStrikeMode: sm, selectedCountry: sc, struckCountry: stc, affectedCountries: ac } = propsRef.current;
        const isSelected = sc === code;
        const isStruck = stc === code || (ac && ac.includes(code));
        const isHovered = hoveredRef.current === code;

        const color = isStruck ? "#ff3b30" : isSelected ? "#00f3ff" : "#00f3ff";
        m.dot.material.color.set(color);
        m.ring.material.color.set(color);

        const scale = isHovered ? 1.5 : isSelected ? 1.3 : 1;
        m.dot.scale.setScalar(scale);
        m.ring.rotation.z += 0.01;

        if (isStruck) {
          const pulse = Math.sin(elapsed * 3) * 0.3 + 1;
          m.ring.scale.set(pulse, pulse, pulse);
        } else {
          m.ring.scale.set(1, 1, 1);
        }
      });

      // Animate bottleneck markers
      scene.children.forEach(child => {
        if (child.userData?.type === "bottleneck") {
          const pulse = Math.sin(elapsed * 2) * 0.2 + 1;
          child.scale.set(pulse, pulse, pulse);
        }
      });

      renderer.render(scene, camera);
    };
    animate();

    // Resize
    const onResize = () => {
      if (!container) return;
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
      if (labelRef.current && container.contains(labelRef.current)) container.removeChild(labelRef.current);
      if (renderer.domElement && container.contains(renderer.domElement)) container.removeChild(renderer.domElement);
      renderer.dispose();
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Update arcs when routes or filters change
  useEffect(() => {
    if (!arcsGroupRef.current) return;
    const group = arcsGroupRef.current;

    // Clear old arcs
    while (group.children.length > 0) {
      const child = group.children[0];
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
      group.remove(child);
    }

    // Filter routes
    let routes = tradeRoutes;
    if (commodityFilter && commodityFilter !== "all") {
      routes = routes.filter(r => r.category === commodityFilter);
    }

    // Create arcs
    routes.forEach(route => {
      const fromPos = COUNTRY_POSITIONS[route.from];
      const toPos = COUNTRY_POSITIONS[route.to];
      if (!fromPos || !toPos) return;

      const arcPoints = generateArcPoints(fromPos, toPos, GLOBE_RADIUS);
      const points = arcPoints.map(p => new THREE.Vector3(p[0], p[1], p[2]));
      const geo = new THREE.BufferGeometry().setFromPoints(points);
      const color = ROUTE_COLORS[route.type] || "#007aff";
      const isHighlighted = selectedCountry === route.from || selectedCountry === route.to ||
                            struckCountry === route.from || struckCountry === route.to;
      const mat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: isHighlighted ? 0.8 : 0.2,
      });
      group.add(new THREE.Line(geo, mat));
    });
  }, [tradeRoutes, commodityFilter, selectedCountry, struckCountry]);

  // Update marker colors when selection changes
  useEffect(() => {
    Object.entries(markersRef.current).forEach(([code, m]) => {
      const isSelected = selectedCountry === code;
      const isStruck = struckCountry === code || affectedCountries.includes(code);
      const color = isStruck ? "#ff3b30" : isSelected ? "#00f3ff" : "#00f3ff";
      m.dot.material.color.set(color);
      m.ring.material.color.set(color);
    });
  }, [selectedCountry, struckCountry, affectedCountries]);

  // Update cursor for strike mode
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
