// SPDX-License-Identifier: GPL-3.0-or-later

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/blacktop/go-plist"
)

// The device ikernel answers as (kernel/identity.h), where the root's firmware is not the
// phone's: the device tree's model, board and target type, the system version of the root,
// and the panel. A phone's root has no such file, and ikernel answers as it always has.
const identityFile = "identity"

const phoneModel = "iPhone14,7"

// The built-in panels, in pixels and pixels an inch, by model (Apple's published sizes).
var panels = map[string][3]int{
	"Watch7,1": {352, 430, 326}, "Watch7,3": {352, 430, 326}, // Series 9, 41 mm
	"Watch7,2": {396, 484, 326}, "Watch7,4": {396, 484, 326}, // Series 9, 45 mm
	"Watch7,5":       {410, 502, 338},   // Ultra 2
	"MacBookAir10,1": {2560, 1600, 227}, // MacBook Air 13" M1
	// iPad mini (6th generation)
	"iPad14,1": {1488, 2266, 326}, "iPad14,2": {1488, 2266, 326},
	"RealityDevice14,1": {1920, 1080, 264}, // Apple Vision Pro (960x540 pt @ 2x)
}

// The kernel's version string of the firmwares whose kernel is not the phone's T8110 one
// (kernel/identity.h has that as its default), from the kernelcache of the same IPSW.
var kernVersions = map[string]string{
}

// writeIdentity writes or removes the identity beside the registry in dir, which is
// System/Library/Caches/idroid of a root (or of a directory with nothing else in it).
func writeIdentity(dir string, dt *dtNode) error {
	path := filepath.Join(dir, identityFile)
	m, _ := dt.prop("model")
	model := cstr(m)
	if model == "" || model == phoneModel {
		if err := os.Remove(path); err != nil && !os.IsNotExist(err) {
			return err
		}
		return nil
	}
	c, _ := dt.prop("compatible")
	t, _ := dt.prop("target-type")
	lines := []string{"machine=" + model, "board=" + cstr(c), "target_type=" + cstr(t)}
	if strings.HasPrefix(model, "Watch") {
		lines = append(lines, "hostname=Apple-Watch")
	} else if strings.HasPrefix(model, "Mac") {
		lines = append(lines, "hostname=Mac")
	} else if strings.HasPrefix(model, "RealityDevice") {
		lines = append(lines, "hostname=Apple-Vision-Pro")
	}
	if strings.HasPrefix(model, "iPad") {
		lines = append(lines, "hostname=iPad")
	}
	var sv struct {
		ProductVersion      string
		ProductBuildVersion string
	}
	root := filepath.Join(dir, "../../../..")
	if b, err := os.ReadFile(filepath.Join(root, "System/Library/CoreServices/SystemVersion.plist")); err == nil {
		if _, err := plist.Unmarshal(b, &sv); err == nil {
			lines = append(lines, "os_version="+sv.ProductVersion, "os_build="+sv.ProductBuildVersion)
		}
	}
	if p, ok := panels[model]; ok {
		lines = append(lines, fmt.Sprintf("panel_width=%d", p[0]), fmt.Sprintf("panel_height=%d", p[1]),
			fmt.Sprintf("panel_ppi=%d", p[2]))
	}
	return writeFileAtomic(path, []byte(strings.Join(lines, "\n")+"\n"))
}
