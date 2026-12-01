const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

export default function ({ parentElement, data, setStateValue }) {
    const surface = parentElement.querySelector("#crop-surface");
    const photo = parentElement.querySelector("#crop-photo");
    const box = parentElement.querySelector("#crop-box");
    photo.width = data.width;
    photo.height = data.height;
    photo.src = data.photo;

    let selection = data.bounds;
    let drag;
    const listeners = new AbortController();
    const options = { signal: listeners.signal };

    function draw(bounds) {
        box.hidden = !bounds;
        if (bounds) {
            const [left, top, right, bottom] = bounds;
            box.style.left = `${left * 100}%`;
            box.style.top = `${top * 100}%`;
            box.style.width = `${(right - left) * 100}%`;
            box.style.height = `${(bottom - top) * 100}%`;
        }
    }

    function apply(bounds) {
        selection = bounds;
        draw(selection);
        setStateValue("bounds", selection);
    }

    function position(event) {
        const area = surface.getBoundingClientRect();
        return [
            clamp((event.clientX - area.left) / area.width, 0, 1),
            clamp((event.clientY - area.top) / area.height, 0, 1),
        ];
    }

    function dragBounds(event) {
        const [x, y] = position(event);
        const [startX, startY] = drag.start;
        return [
            Math.min(x, startX), Math.min(y, startY),
            Math.max(x, startX), Math.max(y, startY),
        ];
    }

    surface.addEventListener("pointerdown", (event) => {
        if (!event.isPrimary || event.button !== 0 || !photo.naturalWidth) return;
        surface.focus({ preventScroll: true });
        drag = { pointer: event.pointerId, start: position(event) };
        surface.setPointerCapture(event.pointerId);
        draw(dragBounds(event));
    }, options);

    surface.addEventListener("pointermove", (event) => {
        if (drag?.pointer === event.pointerId) draw(dragBounds(event));
    }, options);

    surface.addEventListener("pointerup", (event) => {
        if (drag?.pointer !== event.pointerId) return;
        const bounds = dragBounds(event);
        drag = undefined;
        if (bounds[2] - bounds[0] >= 0.01 && bounds[3] - bounds[1] >= 0.01) {
            apply(bounds);
        } else {
            draw(selection);
        }
    }, options);

    surface.addEventListener("pointercancel", () => {
        drag = undefined;
        draw(selection);
    }, options);

    const movement = {
        ArrowLeft: [-0.025, 0],
        ArrowRight: [0.025, 0],
        ArrowUp: [0, -0.025],
        ArrowDown: [0, 0.025],
    };
    surface.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && selection) {
            event.preventDefault();
            apply(null);
        } else if (Object.hasOwn(movement, event.key)) {
            event.preventDefault();
            let [dx, dy] = movement[event.key];
            const [left, top, right, bottom] = selection ?? [0.25, 0.25, 0.75, 0.75];
            if (event.shiftKey) {
                apply([left, top, clamp(right + dx, left + 0.01, 1),
                    clamp(bottom + dy, top + 0.01, 1)]);
            } else {
                dx = clamp(dx, -left, 1 - right);
                dy = clamp(dy, -top, 1 - bottom);
                apply([left + dx, top + dy, right + dx, bottom + dy]);
            }
        }
    }, options);

    draw(selection);
    return () => listeners.abort();
}
