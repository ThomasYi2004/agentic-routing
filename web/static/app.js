// Fluent, layered DAG renderer using D3
(function(){
  const select = document.getElementById('checkpointSelect')
  const refreshBtn = document.getElementById('refreshBtn')
  const details = document.getElementById('details')
  const legendEl = document.getElementById('legend')
  const legendTop = document.getElementById('legendContainer')

  async function listCheckpoints(){
    const res = await fetch('/api/checkpoints')
    const files = await res.json()
    select.innerHTML = ''
    files.forEach(f=>{
      const opt = document.createElement('option')
      opt.value = f; opt.textContent = f
      select.appendChild(opt)
    })
    if(files.length) loadGraph(files[0])
  }

  select.addEventListener('change', ()=>{ if(select.value) loadGraph(select.value) })
  refreshBtn.addEventListener('click', listCheckpoints)

  function roleColor(role){
    if(!role) return '#4C9AFF'
    const r = String(role).toLowerCase()
    if(r.includes('generator')) return '#8BC34A'
    if(r.includes('filter')) return '#FFB74D'
    if(r.includes('solver')) return '#FF7043'
    if(r.includes('core')) return '#9FA8DA'
    return '#6EE7B7'
  }

  function buildLegend(uniqueRoles){
    // build topbar legend (horizontal)
    if(legendTop){
      legendTop.innerHTML = ''
      const wrap = document.createElement('div')
      wrap.className = 'top-legend'
      uniqueRoles.forEach(role=>{
        const item = document.createElement('div'); item.className='legend-item'
        const sw = document.createElement('div'); sw.className='legend-swatch'; sw.style.background=roleColor(role)
        const lbl = document.createElement('div'); lbl.textContent = role || 'unknown'
        item.appendChild(sw); item.appendChild(lbl); wrap.appendChild(item)
      })
      legendTop.appendChild(wrap)
    }
    // also clear side legend to avoid duplicate
    if(legendEl) legendEl.innerHTML = ''
  }

  function clearDetails(){ details.innerHTML = 'Select a node' }

  async function loadGraph(filename){
    try{
      const res = await fetch(`/api/graph/${encodeURIComponent(filename)}`)
      const graph = await res.json()
      render(graph)
    }catch(e){ console.error(e) }
  }

  function render(graph){
    const svg = d3.select('#svgRoot')
    const width = svg.node().clientWidth
    const height = svg.node().clientHeight
    svg.selectAll('*').remove()

    const nodes = graph.nodes
    const links = graph.links

    const roles = Array.from(new Set(nodes.map(n=>n.role||'unknown')))
    buildLegend(roles)

    const paddingX = 40, paddingY = 40, layerGap = 120

    // group nodes by depth (layer)
    const groups = d3.group(nodes, d=>d.depth)
    const depths = Array.from(groups.keys()).sort((a,b)=>a-b)

    // keep layered ordering but sort nodes in each layer ascendingly by id
    const layers = depths.map(depth => (groups.get(depth) || []).map(d=>Object.assign({}, d)))
    layers.forEach(layer=>{
      layer.sort((a,b)=>{
        const ai = Number(a.id), bi = Number(b.id)
        if(!isNaN(ai) && !isNaN(bi)) return ai - bi
        return String(a.id).localeCompare(String(b.id))
      })
      layer.forEach((n,i)=> n._order = i)
    })

    // compute positions
    const positioned = new Map()
    layers.forEach((layer, li)=>{
      const count = layer.length
      const availW = width - paddingX*2
      // compute gap so that spacing between nodes equals spacing to left/right borders
      const gap = count > 0 ? availW / (count + 1) : 0
      layer.forEach((n,i)=>{
        const x = paddingX + gap * (i + 1)
        const y = paddingY + depths[li]*layerGap
        positioned.set(n.id, Object.assign({}, n, {x,y}))
      })
    })

    const container = svg.append('g')
    const bg = container.append('rect').attr('x',0).attr('y',0).attr('width',width).attr('height',height).attr('fill','transparent')

    // zoom/pan
    svg.call(d3.zoom().scaleExtent([0.5, 2.5]).on('zoom', (event)=>{ container.attr('transform', event.transform) }))

    // defs arrow (userSpaceOnUse so marker rotates to match path tangent)
    const arrowLen = 10
    const defs = svg.append('defs')
    defs.append('marker')
      .attr('id','arrow')
      .attr('markerWidth', arrowLen)
      .attr('markerHeight', arrowLen)
      .attr('refX', arrowLen)
      .attr('refY', arrowLen/2)
      .attr('orient', 'auto')
      .attr('markerUnits', 'userSpaceOnUse')
      .append('path').attr('d', `M0,0 L${arrowLen},${arrowLen/2} L0,${arrowLen} z`).attr('fill','#999')

    // draw links
    const linkLayer = container.append('g')
    // bind links to path elements so we can update during drag
    const linkPaths = linkLayer.selectAll('path').data(links).enter().append('path')
      .attr('stroke','#cbd5e1').attr('fill','none').attr('stroke-width',2).attr('marker-end','url(#arrow)')
      .attr('stroke-dasharray', '4 6')
    const nodeRadius = 20
    const arrowPadding = 6
    const updateLinks = ()=>{
      linkPaths.attr('d', d=>{
        const s = positioned.get(d.source)
        const t = positioned.get(d.target)
        if(!s || !t) return ''
        // compute unit vector from s to t
        let dx = t.x - s.x, dy = t.y - s.y
        let L = Math.sqrt(dx*dx + dy*dy) || 1
        let ux = dx / L, uy = dy / L
        // offset start and end by node radius so line doesn't go inside nodes
        const sx = s.x + ux * (nodeRadius + 2)
        const sy = s.y + uy * (nodeRadius + 2)
        // move tx/ty back by nodeRadius + arrowLen + padding so arrow tip sits outside node
        const tx = t.x - ux * (nodeRadius + arrowLen + arrowPadding)
        const ty = t.y - uy * (nodeRadius + arrowLen + arrowPadding)
        // control points along direction vector so tangent aligns with direction to node
        const cdist = Math.min(80, L * 0.3)
        const cx1 = sx + ux * cdist
        const cy1 = sy + uy * cdist
        const cx2 = tx - ux * cdist
        const cy2 = ty - uy * cdist
        return `M ${sx} ${sy} C ${cx1} ${cy1} ${cx2} ${cy2} ${tx} ${ty}`
      })
    }

    // nodes layer
    const nodeLayer = container.append('g')
    const nodeG = nodeLayer.selectAll('g').data(Array.from(positioned.values())).enter().append('g')
      .attr('transform', d=>`translate(${d.x},${d.y})`).style('cursor','pointer')

    nodeG.append('circle').attr('r', 20).attr('fill', d=>roleColor(d.role)).attr('stroke','#0f172a').attr('stroke-width',1)

    nodeG.append('text').attr('x',26).attr('y',4).text(d=>d.role||'').attr('font-size',12).attr('fill','#0f172a')
    nodeG.append('text').attr('x',26).attr('y',18).text(d=>String(d.id)).attr('font-size',11).attr('fill','#333')

    // helper to show details and highlight
    function showDetailsFor(d, element){
      nodeG.selectAll('circle').attr('stroke-width',1).attr('opacity',0.95)
      d3.select(element).select('circle').attr('stroke-width',3).attr('opacity',1)
      details.innerHTML = `<b>id:</b> ${escapeHtml(String(d.id))}<br/><b>role:</b> ${escapeHtml(String(d.role||''))}<pre class='messages'>${escapeHtml(String(d.messages||''))}</pre>`
    }

    // drag behavior to allow repositioning nodes; updates links live
    nodeG.call(d3.drag()
      .on('start', function(event,d){
        // mark as not dragged yet
        d._dragged = false
        d3.select(this).raise()
      })
      .on('drag', function(event,d){
        d._dragged = true
        d.x = event.x; d.y = event.y
        d3.select(this).attr('transform', `translate(${d.x},${d.y})`)
        updateLinks()
      })
      .on('end', function(event,d){
        // if node was not dragged (click), treat as selection
        if(!d._dragged){
          showDetailsFor(d, this)
        }
        // reset flag
        d._dragged = false
      })
    )

    // initial soft animation
    nodeG.attr('opacity',0).transition().duration(600).attr('opacity',1)

    // initial link update
    updateLinks()

    // initial soft animation
    nodeG.attr('opacity',0).transition().duration(600).attr('opacity',1)

    function escapeHtml(s){ return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;') }
  }

  // init
  listCheckpoints()
  clearDetails()

})();
