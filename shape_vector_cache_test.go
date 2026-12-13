package onnx

import (
	"slices"
	"testing"
)

func TestShapeVectorCache(t *testing.T) {
	var cache shapeVectorCache

	first, cached, err := cache.getOrCreate([]int64{1, 8, 384})
	if err != nil || !cached || first == nil {
		t.Fatalf("first getOrCreate = (%v, %v, %v), want cached tensor", first, cached, err)
	}

	second, cached, err := cache.getOrCreate([]int64{1, 8, 384})
	if err != nil || !cached || second != first {
		t.Fatalf("second getOrCreate = (%p, %v, %v), want same pointer %p", second, cached, err, first)
	}

	vals, err := second.Int64Values()
	if err != nil || !slices.Equal(vals, []int64{1, 8, 384}) {
		t.Fatalf("cached values = %v, %v", vals, err)
	}

	// Empty shape vector is cached cleanly.
	empty1, cached, err := cache.getOrCreate(nil)
	if err != nil || !cached || empty1 == nil {
		t.Fatalf("empty getOrCreate = (%v, %v, %v)", empty1, cached, err)
	}
	empty2, cached, err := cache.getOrCreate([]int64{})
	if err != nil || !cached || empty2 != empty1 {
		t.Fatalf("empty second getOrCreate = (%p, %v, %v), want %p", empty2, cached, err, empty1)
	}

	// Vectors longer than shapeVectorCacheMaxLen bypass the cache safely.
	longVals := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9}
	longT, cached, err := cache.getOrCreate(longVals)
	if err != nil || cached || longT == nil {
		t.Fatalf("long getOrCreate = (%v, %v, %v), want uncached tensor", longT, cached, err)
	}

	// Nil receiver falls back to uncached allocation.
	var nilCache *shapeVectorCache
	tNil, cached, err := nilCache.getOrCreate([]int64{2, 4})
	if err != nil || cached || tNil == nil {
		t.Fatalf("nil cache getOrCreate = (%v, %v, %v)", tNil, cached, err)
	}

	// Eviction cap: entries beyond shapeVectorCacheMaxEntries do not grow the map.
	var full shapeVectorCache
	for i := 0; i < shapeVectorCacheMaxEntries+10; i++ {
		_, c, getErr := full.getOrCreate([]int64{int64(i)})
		if getErr != nil {
			t.Fatal(getErr)
		}
		if i < shapeVectorCacheMaxEntries && !c {
			t.Fatalf("entry %d should have been cached", i)
		}
		if i >= shapeVectorCacheMaxEntries && c {
			t.Fatalf("entry %d should have bypassed full cache", i)
		}
	}
	if len(full.entries) != shapeVectorCacheMaxEntries {
		t.Fatalf("cache len = %d, want %d", len(full.entries), shapeVectorCacheMaxEntries)
	}
}
