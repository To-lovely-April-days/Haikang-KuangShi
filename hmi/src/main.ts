import { createApp } from "vue";
import { createRouter, createWebHashHistory } from "vue-router";
import App from "./App.vue";
import { start } from "./store";
import "./hmi.css";
import "./app.css";

import Start from "./pages/Start.vue";
import Control from "./pages/Control.vue";
import Samples from "./pages/Samples.vue";
import Adjust from "./pages/Adjust.vue";
import Camera from "./pages/Camera.vue";
import Advanced from "./pages/Advanced.vue";
import Blow from "./pages/Blow.vue";
import Fleet from "./pages/Fleet.vue";
import Boxes from "./pages/Boxes.vue";
import MasterStart from "./pages/MasterStart.vue";
import MasterControl from "./pages/MasterControl.vue";
import MasterAdjust from "./pages/MasterAdjust.vue";
import Faults from "./pages/Faults.vue";
import Engineer from "./pages/Engineer.vue";

const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    { path: "/", component: Start },
    { path: "/control", component: Control },
    { path: "/samples", component: Samples },
    { path: "/adjust", component: Adjust },
    { path: "/camera", component: Camera },
    { path: "/advanced", component: Advanced },
    { path: "/blow", component: Blow },
    { path: "/fleet", component: Fleet },
    { path: "/boxes", component: Boxes },
    // 总控的四个页面 + 故障信息
    { path: "/m", component: MasterStart },
    { path: "/m/control", component: MasterControl },
    { path: "/m/adjust", component: MasterAdjust },
    { path: "/m/faults", component: Faults },
    { path: "/eng", component: Engineer },
    // 总控里进入某个盒子：界面由 App.vue 整屏内嵌那个盒子自己的界面，这里只占个路由
    { path: "/box/:id(\\d+)", component: { render: () => null } },
    { path: "/:rest(.*)*", redirect: "/" },
  ],
});

start();
createApp(App).use(router).mount("#app");
